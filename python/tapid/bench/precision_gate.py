"""Strict streamed acceptance without CUDA imports or relaxed tolerances."""
def assess_streamed(report, token_lengths, repeats):
    expected_layers={str(i) for i in range(report['layers'])}
    keys=[f'{tokens}-r{r}' for tokens in token_lengths for r in range(repeats)]
    cases=report['cases']
    complete=(set(cases)==set(keys) and report.get('completed_layers')==report['layers']
        and all(set(c['layers'])==expected_layers and c.get('final') is not None for c in cases.values()))
    if not complete:
        report.update(complete=False,numerical_gate_passed=False,router_gate_passed=False,passed=False)
        return report
    layer_values=[layer for case in cases.values() for layer in case['layers'].values()]
    report['intermediate_outputs_passed']=all(layer['output']['passed'] and layer['output']['finite'] for layer in layer_values)
    report['router_sets_match_reference']=all(not layer['router_set_mismatch_rows'] for layer in layer_values)
    report['router_order_matches_reference']=all(not layer['router_order_mismatch_rows'] for layer in layer_values)
    report['router_gate_passed']=report['router_sets_match_reference'] and report['router_order_matches_reference']
    report['numerical_gate_passed']=report['intermediate_outputs_passed'] and all(c['final']['passed'] and c['final']['finite'] for c in cases.values())
    report['intermediate_repeat_identity']={str(tokens):all(len({cases[f'{tokens}-r{r}']['layers'][layer]['output']['sha256'] for r in range(repeats)})==1 for layer in expected_layers) for tokens in token_lengths}
    report['repeat_identity']={str(tokens):len({cases[f'{tokens}-r{r}']['final']['sha256'] for r in range(repeats)})==1 for tokens in token_lengths}
    report['complete']=True
    report['passed']=(report['numerical_gate_passed'] and report['router_gate_passed']
        and all(report['repeat_identity'].values()) and all(report['intermediate_repeat_identity'].values())
        and all(report.get('resident_bitwise_equivalence',{}).values()))
    return report
