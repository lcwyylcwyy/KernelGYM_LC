from pause import *
assert LINEAGE=='B' and R.name=='wr2_from7000_r3' and verified()==latest()==7000
assert not any(p.exists() for p in [R/'driver_started.json',HERE/'authorized.json',HERE/'activated.json'])
atomic(D/'pins.json',seal())
pin=sha(D/'pins.json')
atomic(HERE/'seal.sha',pin)
atomic(R/'launch_manifest.json',dict(pins_sha256=pin,config_sha256=sha(R/'resolved_config.json'),parent=str(R.with_name('wr2_after6950')),origin=7000,target=10000))
sealed()
print(pin)

