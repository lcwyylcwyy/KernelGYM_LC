from pause import *
from collections import Counter
sealed()
scores=readj(HERE/'scores.json')
included=readj(D/'review.json')['rows'][592:]
assert len(scores)==24 or int((R.with_name("wr2_after6950")/'checkpoints/bn_verified/LATEST').read_text())>=7047
proof=readj(HERE/'dry_verified.json')
assert proof['pins']==sha(D/'pins.json')
causes=readj(HERE/'causes.json')
table=[]
for i in range(24):
    key=393000+i
    t=causes.get(str(key))
    kind=['G1','G2','S1','S2'][i//6]
    if not t:
        table.append(f'|{kind}|{key}|未完成||||否|')
        continue
    assert [kind,key,t['strict'],t.get('cause_unresolved',0)] in scores
    keep=any(r['index']==key for r in included)
    assert keep==(1<=t['strict']<=11 and not t.get('cause_unresolved'))
    table.append('|'+ '|'.join(map(str,[kind,key,t['raw'],t['strict'],t['missing_switch'],t.get('cause_unresolved',0),'是' if keep else '否']))+'|')
out=f"""# WR2 7050 回滚准备：仅准备，未切换

[KNOWN] 生成于 {time.ctime()}。WR2 R2 继续训练；无自动回滚。7050 训练旁评，原评估补 OOM，独立观察器对剩余超时做串行补测，报告写入 small_probe/from_codex_wr2_bn_7050_scores_20261226.md。仅在评估完成、双对 <37/88、Claude 明确发 GO ROLLBACK 7000 且人工写入绑定哈希的授权时才可切换。非 BN 分数不触发。基线回放见 ops/analysis7000/summary.json：47/55/37，缺 .training 20。缺切换为代码文本指标，不证明分支语义。

[KNOWN] 准备目录 {D}，HDD {R}，SSD {N}。起点仅来自 {R.with_name('wr2_after6950')}/checkpoints/milestone_checkpoints/global_step_7000。stage.log 和原 bn_verified/7000.json 对照 12/12 通过，包含五个核心文件。第一轮 CPU 临时演练漏建测试用 nvme 父目录，已补齐重跑。未删除或移动原有记录。独立 R3 pins.json SHA256：{proof['pins']}。

[COMPUTED] 回放见 ops/replay_7000.json：数据游标 117，困难组 170，pending 1，复习 head 91。后续 64 个索引一致，同库 96 次提案一致，扩容后 96 次重载提案一致。592 条原题顺序、分数、上次提案位置不变。双模式认证表与 R2 相同，7001 起适用；384 行 train 原样保留。新题限原 Wide 通道，复习最多 1/8。保持 LR、KL、奖励、容差、覆盖率、超时和目标 10000，SSD 最新、50 步异步归档，评估与训练并行，常量每 5 步，延用恢复条件及次数上限。

[KNOWN] ops/handoff.py simulate 使用真实 7000 队列/游标/调度状态和临时小型模型、优化器文件模拟 7051 → 7052 普通保存退出 → 7000 → 7001。拒绝缺授权、37/88、里程碑停止请求和不完整写入，发布后才放行。见 ops/dry_verified.json。未运行 GPU 切换。已通过 ops/check_all.py、ops/test_recover.py、ops/validate_review.py。

[INFERRED] 预拷贝和哈希校验在停机前完成；按 R2 7010 的保存至优化器加载约 161 秒估计，恢复到 rollout 约 3–6 分钟，目标低于 10 分钟，不包含旧更新等待或新更新时长。

[KNOWN] 首版探测输入全正，不满足 BN 变换范围；记录隔离在 ops/probe_positive_invalid，不计入。正式题号 393000–393023，输入零中心，24 × 32 个种子过跨零检查。按参考 SHA、规范 AST、形状与 WR2、复习库、留出及完整 100 题比对；并非语义等价证明。正式结果见 ops/probe 和 ops/causes.json。每题 16 条，需 train、eval、switch 均通过且满足原审计。未决不计错、整题不入库。

[COMPUTED] 保留 {len(included)} 道：{[x['index'] for x in included]}。复习库共 {592+len(included)} 道。

|类型|ID|主数值对|严格通过|无 .training|未决|保留|
|---|---:|---:|---:|---:|---:|---|
"""+'\n'.join(table)+'\n'
for i,k in enumerate(['G1','G2','S1','S2']):
    total=Counter()
    for key,c in causes.items():
        if (int(key)-393000)//6==i:total.update(c)
    out+=f'\n[COMPUTED] {k}: {dict(total)}\n'
assert not (HERE/'authorized.json').exists() and not (R/'driver_started.json').exists()
atomic(D.parent/'small_probe/from_codex_wr2_7050_rollback_prep_20261226.md',out)
print('receipt',len(included),proof['pins'])
