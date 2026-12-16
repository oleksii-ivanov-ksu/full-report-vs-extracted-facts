import re

from . import textproc as p

CORE = {'covered', 'missing', 'contradicted', 'uncertain'}


STATES = {'correct', 'missing', 'incorrect', 'unclear'}


def label_errors(result, card):
    if not isinstance(result, dict):
        return ['missing parsed object']
    fail = []
    units = {u['unit_id']: u['text'] for u in card['answer_units']}
    def evidence(items, needed):
        if not isinstance(items, list) or (needed and not items) or (not needed and items):
            return False
        return all(isinstance(x, dict) and x.get('unit_id') in units and
                   isinstance(x.get('quote'), str) and bool(x['quote'].strip()) and
                   x['quote'] in units[x['unit_id']] for x in items)
    core = result.get('core_label')
    if core not in CORE:
        fail.append('invalid core')
    if not evidence(result.get('core_evidence'), core != 'missing'):
        fail.append('invalid core evidence')
    details = result.get('details')
    expected = {d['detail_id'] for d in card['target']['details']}
    if not isinstance(details, list) or any(not isinstance(d, dict) for d in details):
        return fail+['invalid details array']
    ids = [d.get('detail_id') for d in details]
    if len(ids) != len(expected) or set(ids) != expected:
        fail.append('detail IDs differ')
    for detail in details:
        if detail.get('status') not in STATES:
            fail.append('invalid detail state')
        if not evidence(detail.get('evidence'), detail.get('status') != 'missing'):
            fail.append('invalid detail evidence')
    if not isinstance(result.get('reason'), str) or not result['reason'].strip():
        fail.append('missing reason')
    return fail


def reference_errors(value,blocks):
    if not isinstance(value,dict) or not isinstance(value.get('parents'),list):return ['missing parents']
    parents=value['parents'];expected=[f'F{i:02d}' for i in range(1,13)]
    if [x.get('reference_id') for x in parents]!=expected:return ['Require ordered F01..F12']
    by_id={b['source_id']:b['text'] for b in blocks};errors=[]
    for parent in parents:
        rid=parent['reference_id'];quotes=parent.get('source_quotes',[])
        if parent.get('materiality') not in ['high','medium']:errors.append(rid+': materiality')
        if not isinstance(parent.get('description'),str) or not parent['description'].strip():errors.append(rid+': description')
        if not isinstance(quotes,list) or not 1<=len(quotes)<=4:errors.append(rid+': source quotes')
        else:
            for q in quotes:
                if not isinstance(q,dict) or q.get('source_id') not in by_id or not isinstance(q.get('text'),str):errors.append(rid+': quote schema');continue
                if not 20<=len(q['text'])<=600 or p.norm(q['text']) not in p.norm(by_id[q['source_id']]):errors.append(rid+': quote location/length')
        atoms=parent.get('atoms',[])
        if not isinstance(atoms,list) or len(atoms)!=1:errors.append(rid+': require one atomic proposition');continue
        atom=atoms[0]
        if atom.get('atom_id')!=rid+'.a':errors.append(rid+': atom ID')
        if atom.get('kind') not in ['trend','level','event','forecast','risk','other']:errors.append(rid+': atom kind')
        if not isinstance(atom.get('core_statement'),str) or not atom['core_statement'].strip():errors.append(rid+': core')
        if not isinstance(atom.get('essential_qualifiers'),list):errors.append(rid+': qualifiers')
        details=atom.get('details')
        if not isinstance(details,list):errors.append(rid+': details');continue
        ids=[]
        for detail in details:
            if not isinstance(detail,dict):errors.append(rid+': detail schema');continue
            did=detail.get('detail_id');ids.append(did)
            if not isinstance(did,str) or not re.fullmatch('[a-z][a-z0-9_]*',did):errors.append(rid+': detail ID')
            if not isinstance(detail.get('requirement'),str) or not detail['requirement'].strip():errors.append(rid+': requirement')
            if not isinstance(detail.get('accepted_alternatives'),list):errors.append(rid+': alternatives')
            if type(detail.get('error_affects_core')) is not bool:errors.append(rid+': explicit error flag')
        if len(ids)!=len(set(ids)):errors.append(rid+': duplicate details')
    return errors


def targets(reference):
    return [{**atom,'source_quotes':parent['source_quotes']} for parent in reference['parents'] for atom in parent['atoms']]


def answer_units(answer):
    return [{'unit_id':f'C{i:02d}','text':x['statement']} for i,x in enumerate(answer['claims'])]+[{'unit_id':'S','text':answer['summary']}]


def score_errors(value,expected,units,blocks=None):
    if not isinstance(value,dict) or not isinstance(value.get('evaluations'),list):return ['missing evaluations']
    rows=value['evaluations'];by_id={x['atom_id']:x for x in expected};ids=[x.get('atom_id') for x in rows]
    if len(ids)!=len(by_id) or set(ids)!=set(by_id):return ['target IDs differ']
    errors=[]
    for row in rows:
        target=by_id[row['atom_id']]
        errors += [row['atom_id']+': '+e for e in label_errors(row,{'target':target,'answer_units':units})]
        states={x.get('detail_id'):x.get('status') for x in row.get('details',[])}
        if any(x['error_affects_core'] and states.get(x['detail_id'])=='incorrect' for x in target['details']) and row.get('core_label')!='contradicted':
            errors.append(row['atom_id']+': essential incorrect detail requires contradicted core')
    if blocks is not None:
        expected_claims={x['unit_id'] for x in units if x['unit_id'].startswith('C')}
        claims=value.get('claims');source={x['source_id']:x['text'] for x in blocks}
        if not isinstance(claims,list):return errors+['missing claim assessments']
        ids=[x.get('unit_id') for x in claims]
        if len(ids)!=len(expected_claims) or set(ids)!=expected_claims:errors.append('claim IDs differ')
        for claim in claims:
            verdict=claim.get('verdict');evidence=claim.get('source_evidence')
            if verdict not in ['supported','partial','contradicted','unsupported','unverifiable']:errors.append('invalid support label')
            if not isinstance(evidence,list):errors.append('invalid source evidence');continue
            if verdict in ['supported','partial','contradicted'] and not evidence:errors.append('support needs evidence')
            for q in evidence:
                if not isinstance(q,dict) or q.get('source_id') not in source or not isinstance(q.get('quote'),str) or not q['quote'].strip() or p.norm(q['quote']) not in p.norm(source[q['source_id']]):
                    errors.append('source evidence not found')
    return errors


def audit_errors(value,reference):
    if not isinstance(value,dict) or not isinstance(value.get('parents'),list):return ['missing audit parents']
    ids=[x.get('reference_id') for x in value['parents']];expected={x['reference_id'] for x in reference['parents']}
    if len(ids)!=len(expected) or set(ids)!=expected:return ['audit IDs differ']
    return [x['reference_id']+': '+('; '.join(x.get('issues',[])) or 'revise') for x in value['parents']
            if x.get('status')!='pass' or x.get('issues')!=[]]


def admit_facts(value,blocks):
    accepted=[];rejected=[];by_id={x['source_id']:x['text'] for x in blocks}
    facts=value.get('facts',[]) if isinstance(value,dict) else []
    if not isinstance(facts,list):facts=[]
    for i,fact in enumerate(facts):
        valid=isinstance(fact,dict) and isinstance(fact.get('description'),str) and bool(fact['description'].strip()) and fact.get('source_id') in by_id and isinstance(fact.get('source_quote'),str)
        if valid:valid=20<=len(fact['source_quote'])<=600 and p.norm(fact['source_quote']) in p.norm(by_id[fact['source_id']])
        if valid and len(accepted)<20:accepted.append({k:fact.get(k,'event') for k in ['kind','description','source_id','source_quote']})
        else:rejected.append({'index':i,'fact':fact,'reason':'schema_or_quote_not_grounded_or_limit'})
    return {'accepted':accepted,'rejected':rejected}


def view_valid(value):
    return p.validate_view(value) and len(value['claims'])<=8
