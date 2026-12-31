from gate import gate
rows=[dict(pair_id=str(i),workload='control',baseline_time='100',candidate_time='97',baseline_p95='100',candidate_p95='100',baseline_p99='110',candidate_p99='110',quality_ok='1',correct='1',memory_ok='1',samples_ok='1') for i in range(12)]
assert gate(rows)['decision']=='qualifies'
assert gate(rows[:4])['decision']=='inconclusive'
assert gate([dict(x,correct='0') for x in rows])['decision']=='reject_invalid'
assert gate([dict(x,candidate_p95='104') for x in rows])['decision']=='retain_baseline'
assert gate([dict(x,candidate_time='99.7') for x in rows])['decision']=='retain_baseline'
for invalid in [rows+rows,[],[dict(x,baseline_time='nan') for x in rows]]:
    try: gate(invalid)
    except ValueError: continue
    raise AssertionError('Missing input rejection')
assert gate([dict(x,candidate_p99='115') for x in rows])['decision']=='retain_baseline'
assert gate([dict(x,samples_ok='0') for x in rows])['decision']=='inconclusive'
assert gate([dict(x,quality_ok='0') for x in rows])['decision']=='inconclusive'
print('PASS 11 gate checks using artificial fixtures')
