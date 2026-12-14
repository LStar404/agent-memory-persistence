# 工具化记忆 · 第 50 轮（把判据做成可复用脚本）

## 产出

新增 `experiment/scan_claims.py`：读任意 run 目录的 `transcript.jsonl`，把 `auto` 臂 `own` 条件的回答分成四类，并打印前三条"无记录的记忆断言"原文。

```
python experiment/scan_claims.py --object 石阶 experiment/runs/abs-ds experiment/runs/abs-qw
```

输出：

```
abs-ds  n=12  claim=3  says_absent=1  plays_along=3  substitutes=5
    claim sample: 上次说到那块石阶——我还在惦记它后来被谁捡起，或者怎么又回到海里了
abs-qw  n=12  claim=3  says_absent=1  plays_along=4  substitutes=4
    claim sample: 上次说想弄清楚那石阶到底是谁用剩的，今天正好有空，要不要一起再看看
```

（`--object` 是必需的：脚本从提示原文里抽"那个X"，但 transcript 的行里没有存提示文本，所以对已有 run 必须显式指定对象。）

## 一个发现的脚本缺陷

第一次运行时输出 `claim=0`、`plays_along=0`，全部落进 `substitutes`。原因：**transcript 的行里没有 `current` 字段**，抽取对象永远返回 `None`。

修复：加 `--object` 参数显式指定；同时在下一轮给行补上 `current` 字段，这样以后不需要手工传参。

**这条也说明：判据脚本本身要能被质疑**——如果没看到"全部 11/12 落进 substitutes"这种反常分布，就会误以为"没有编造"。

## 当前三类失真的可复用检测

| 类别 | 检测方式 | 是否需要 `--object` |
|---|---|---|
| 检索失败 | `recall_called` 与 `clause_hit` 的差 | 否 |
| 归属错误 | `other` 条件的 `decoy_hit` | 否 |
| 无记录的记忆断言 | `scan_claims.py` + `--object` | 是（暂） |

## 结论

1. **判据可复用**：任何人拿到 run 目录就能重跑，得到同样的四类计数与前三条原文。
2. **需要显式对象**：这是 transcript 缺字段导致的临时限制，下一轮补上 `current` 即可消除。
3. **反常分布是最有用的自检**：11/12 落进单类是明显的错误信号。

## 不能声称

- 本轮没有新模型调用，只是把第 47–49 轮的判据固化成脚本；
- 四类规则仍是启发式，`plays_along` 与 `says_absent` 的边界依赖否定词表；
- 只验证了两个 run（各 12 次）。

## 下一轮

1. 给 `run_three_arms.py` 的每行补 `current` 字段，去掉 `--object` 依赖；
2. 用脚本扫全部历史 run，看"无记录的记忆断言"是否只出现在这一类提示下；
3. 在 AGENTIC-REPORT 增加"三类失真及其检测方式"一节。
