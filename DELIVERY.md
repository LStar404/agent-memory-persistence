# 阅读、解包与核验实验资料

最新一阶段从[《旧稿还在，邀请已经变了》](docs/story-writing-continuity-across-encounters.md)开始。项目入口见 [README](README.md)，早期总体研究见[研究论文](docs/research-paper.md)。

## 核验最新阶段的独立证据包

下载本阶段 ZIP，先用证据索引中的 `archive_sha256` 核对 ZIP，再运行包内的核验脚本。在 ZIP 所在目录打开终端，执行以下两行。 [证据索引](https://github.com/LStar404/agent-memory-persistence/blob/1c9473162a81442cc7d595d01a9792ce39360927/docs/story-writing-continuity-across-encounters-evidence.json) · [独立证据包](https://github.com/LStar404/agent-memory-persistence/blob/1c9473162a81442cc7d595d01a9792ce39360927/archives/story-writing-continuity-across-encounters-20261203.zip)

```powershell
python -m zipfile -e story-writing-continuity-across-encounters-20261203.zip story-writing-evidence
python story-writing-evidence/verify.py story-writing-continuity-across-encounters-20261203.zip
```

脚本检查归档成员、完整应用输入和调用账目。包内保留公开输入、行动结果、失败与复演记录。提供者回执核验在发布前于本地完成。

## 重建早期发布副本

1. 下载 `archives/archive-index.json`、根目录的 `derivative-manifest.json`，以及索引列出的全部 `archives/part-*.zip`。每个文件都是可以单独打开的标准 ZIP。
2. 根据 `archives/archive-index.json` 核对每个 ZIP 的 SHA-256。每包尽量不超过 1 MiB；单个文件无法压到该大小时会独占一包，并明确标注。
3. 新建一个空目录，将全部 ZIP 解压到这个同一目录。成员已经使用原仓库的相对路径，不要给每个包额外套一层同名目录，也不要解压覆盖原始审计工作区。
4. 根据 `archives/archive-index.json` 核对每个成员的路径、字节数和 SHA-256，再根据 `derivative-manifest.json` 核对候选文件的 `derivative_sha256`。打包时会实际解压每个成员，并与已验证发布副本逐字节比较；上传后的下载校验仍由接收者完成。

`Git blob SHA-1` 是给文件内容加上 Git 对象类型和长度后计算的标识。校验文件内容优先使用清单中的 SHA-256。请按清单中的发布版本核验，仓库首页和阅读说明会继续修订。

## 原始证据与脱敏副本

为避免公开本机个人路径，部分文件在发布副本中进行了明确记录的替换。`derivative-manifest.json` 同时保留原始文件和发布副本的哈希及替换数量。旧审计里的原始哈希仍然描述原始字节；发生替换的副本不再匹配该哈希，不能将它声称为原始文件或把旧审计自动算作对副本的重新审计。

应先验证发布副本清单，再解释其中的历史审计记录。原始文件没有因打包而被覆盖。有限的隐私检查、路径替换和压缩包验证不等于全面脱敏保证，也不自动授予额外许可证。
