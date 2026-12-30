"""The T3 state replay only vetoes a pass; never use it to award coverage."""
def instrument_t3(code, task):
    assert task["rung"]=="T3"
    c=int(task["shape"][1])
    return code+f'''

import torch
class _TransitionReplay(ModelNew):
    def forward(self, x):
        before = {{}}
        for name, start, end in (("running_mean", -3.5, -1.2), ("running_var", 1.4, 4.5)):
            actual = dict(self.named_buffers()).get(name)
            if actual is None or actual.shape != ({c},) or actual.dtype != torch.float32 or actual.device != x.device:
                raise RuntimeError("BN_BRIDGE_STATE:missing_or_invalid_"+name)
            target = torch.linspace(start, end, {c}, dtype=torch.float32, device=x.device)
            if not torch.allclose(actual, target, atol=1.e-6, rtol=1.e-6):
                raise RuntimeError("BN_BRIDGE_STATE:incorrect_"+name)
            before[name] = actual.detach().clone()
        y = super().forward(x)
        for name, saved in before.items():
            actual = dict(self.named_buffers()).get(name)
            if actual is None or actual.dtype != saved.dtype or actual.device != saved.device:
                raise RuntimeError("BN_BRIDGE_STATE:missing_or_invalid_"+name)
            if not torch.equal(actual, saved):
                raise RuntimeError("BN_BRIDGE_STATE:incorrect_"+name)
        return y
ModelNew = _TransitionReplay
'''

def t_trials(md):
    return md.get("correctness_trials")=="(5 / 5)" and md.get("bn_probe_status")=="not_applicable"
