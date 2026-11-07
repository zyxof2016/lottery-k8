# 2026-10-31 号码池交集入口修复上线

上线版本 `20261031-intersection-804ad7809e`，镜像 `sha256:1dbe45e43edb8bcb653f3dbb83252f8b2daa853f6603ac8c8fe4a000a37e9bae`。最终线上验收记录于北京时间 2026-10-31 00:55:39 取得独立时间戳；下载后已再次校验签名和附件摘要。

根因与范围见 [故障说明](incident-20261031-intersection.md)。从当前已部署的签名源码包构建，只改三个前端文件，新增一个回归测试和一份故障说明；共核验 181 个源码文件。算法、Python 后端、原生二进制与固定研究源文件保持部署基线原值。

真实 Chromium 通过公开 HTTPS 页面验证，未替换页面、脚本或接口：

| 检查入口 | 自动冻结池 | 当前其他来源 | 结果 |
| --- | ---: | ---: | --- |
| 2026288 期原故障手动档案 | 61 | 1 | 修复前只有 1 个可选池，修复后共 62 个 |
| 2026288 期每日自动档案 | 61 | 0 | 合并后没有重复计入 |
| 2026290 期每日自动档案 | 62 | 0 | 切换期号后显示当期数据 |
| 2026290 期单份留档 | 62 | 1 | 查看单份留档也保留完整自动列表 |

浏览器实际勾选 2026288 期的自适应融合与选十 11 码复式，交集为 `06 31 62 80`，与独立读取原始冻结票组计算的结果一致。清除搜索恢复完整列表；刷新保留两池选择；切换期号保留选择并显示跨期提示。隔离测试浏览器中预置的已保存池未被覆盖。桌面 1280×980 与手机 390×844 截图均已人工查看，无水平溢出；7 项浏览器检查通过，无页面异常、接口错误或生产 API 写入。

70 项 Node 测试通过，包括新增 10 项回归；实际部署镜像内 5 项 Rust HTTP 测试通过。本次未重复运行完整 Python 测试集。公开页面及两个版本化脚本的内容摘要与发布包一致。

升级前后 2408 个受保护原始数据文件摘要完全相同；12 个保存方案及每日、前瞻复盘摘要保持一致。自动发布服务运行成功，2026290 期仍为已冻结，研究记录 18 行；发布、同步、备份、监控四个定时器均正常。升级前后及最终备份均验证可恢复，保留上一版本回退入口。

证据位置：

- [线上浏览器结果](../../data/research_runs/deployment-20261031-intersection-v1/browser-live.json)
- [原故障入口修复后截图](../../data/research_runs/deployment-20261031-intersection-v1/live-manual-existing-selection.png)
- [本期单份留档入口截图](../../data/research_runs/deployment-20261031-intersection-v1/live-latest-manual.png)
- [手机截图](../../data/research_runs/deployment-20261031-intersection-v1/live-mobile-manual.png)
- [签名验收记录](../../data/research_runs/deployment-20261031-intersection-v1/operations-verification.json)
- [本地签名与附件复核](../../data/research_runs/deployment-20261031-intersection-v1/local-verification.json)
- [修复前实际截图](../../data/research_runs/incident-20261031-intersection-v1/before-manual.png)

上线前使用本地资源的预览记录另存为 `browser-preview.json`，与上述真实线上 `browser-live.json` 明确分开。
