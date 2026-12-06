# production/ — polar-plus-v2 生产管线

状态：**管线完整可跑**。全球一次成图 2 分 24 秒、峰值内存 3.1 GB、产出 23.9 MB。

```bash
cd production
python -m ppv2.cli --out out_field --publish      # 找最新完整文件 → 全球 → 发布
python -m ppv2.cli --at 2026-12-06T05:00:00Z --out out_field   # 指定整点，不回溯
python -m ppv2.cli --gcc ../tmp/v2b_1700.nc --out out_field   # 指定文件
python -m ppv2.cli --gcc ../tmp/v2b_1700.nc \
    --lat0 20 --lat1 36 --lon0 100 --lon1 118 --out out_cn    # 某个窗口，做 QC
```

产出（`root.json` 是客户端唯一要轮询的文件）：

```
L0/tau/{px,nx,py,ny,pz,nz}.webp     0.33 MB   256² 每面
L1/tau/…  L1/flags/…                4.65 MB  1024²
L2/tau/…  L2/flags/…               16.74 MB  2048²
aux/{cth,cbh,albedo}/…              2.16 MB   512²
root.json  metrics.json
```

- [PRODUCTION-PLAN.md](PRODUCTION-PLAN.md) — 开发报告、被否决的方案和理由。
- `tests/` — 66 个单元测试：`python -m unittest discover -s tests`。
- `tools/render_qc.py` — 把发布结果画成图（同样的算子，日月两种光）。
  本次全球场的效果：![全球场，日/月两种光](../docs/v8_global_field_sun_moon.png)
- `tools/gate_survey.py` — M0 仪器：在真实文件上测门限。

## 部署（已经上线）

线上地址 **https://unknown70022024.github.io/polar-plus-v2/**

```
root.json         客户端唯一要轮询的清单（baseUrl / timestamp / version / operator / levels）
L0 L1 L2          tau + flags 六面
aux               cth / cbh / albedo 512²
storms.json       闪电（镜像 v1，v1 仍是权威）
aurora.json       极光（NOAA OVATION 本地抓取，失败时镜像 v1）
index.html        站点根默认文档
sidecars.json     侧车的来源与时间
metrics.json      本次构建的自审计
```

线上第一版（2026-12-06 11:00Z）就是这个管线自己出的：

![线上第一版云场](../docs/v9_live_field_20261206.png)

注意球体下方那块**灰色平顶**：南纬 70° 以南整片没有反演（本文件全球缺 22.9%），
渲染成均匀的 0.12 反照率灰。`FLAG_NO_RETRIEVAL` 已标注，客户端可以据此遮掉而不是画成云。

**每 4 小时**由本机 cron 跑一次，用 SSH 推到 `gh-pages`（单提交、force push，仓库恒定 ~22 MB）：

```
17 */4 * * *  /home/unknown_user/polar-v2-deploy.sh
```

`deploy.sh` 做六件事：解析最新健康文件 → 12 段并行下载（可续传，按 URL 缓存）→
构建（门限强制）→ 挂侧车 → `python -m ppv2.publish`（SSH 推送）→ 清理。
日志在 `logs/deploy_<UTC>.log`，cron 的 stderr 在 `logs/cron.log`。

手动跑一次：

```bash
cd production && ./deploy.sh          # 完整一轮
python -m ppv2.publish --dir ../out_field   # 只重推已有的树
```

退出码语义：0 已发布或无事可做，2 门限拒绝，3 无输入，4 源文件读取期间被改写，1 出错。

**客户端要注意的两件事（实测）**

1. Pages 给 `root.json` 的响应头是 `cache-control: max-age=600`（实测 CDN `age` 已到 352 s），
   所以轮询要带缓存参数 `root.json?t=<hour>`，或者接受最多 10 分钟滞后；也支持
   `etag`/`last-modified` 条件请求，304 很便宜。
2. 默认取 L1（4.34 MB 六面）；L2（15.17 MB 六面）只在放大时取。本机到 Pages 的实测速度
   在 41 KB/s – 270 KB/s 之间跳，单面 L2 冷取最坏要几十秒。

## 模块

| 模块 | 层 | 职责 |
|---|---|---|
| `ppv2/field.py` | L1 | 六个 GCC 变量 → 柱场（τ/相态/顶底高/地表反照率/封顶/无反演） |
| `ppv2/operator.py` | L2 | 闭式算子 + 黄金向量（与 `l2_rt` 产品路径逐点一致，误差 4e-6） |
| `ppv2/reader.py` | 输入 | 把 84 Mpx 的文件按纬度带读出，远端走 range |
| `ppv2/mosaic.py` | 编码 | 逐带 → 五张 uint8 码平面（215 MB 工作集） |
| `ppv2/pack.py` | 传输 | 8 位 log τ、高度、flags、WebP 无损 |
| `ppv2/cube.py` | 传输 | 等经纬 ↔ 六面立方体（正向 + 逆向，往返误差 < 1 码） |
| `ppv2/health.py` | 门 | 逐变量面积加权完整性（v1 的设计） |
| `ppv2/fetch.py` | 输入 | 候选发现、体积预筛、发布下界（v1 的设计） |
| `ppv2/publish.py` | 发布 | 单提交孤儿分支 + force push |
| `ppv2/build.py` | — | 码平面 → 金字塔 + `root.json` |
| `ppv2/cli.py` | — | 一条命令，退出码 0/2/3/1 |
| `ppv2/config.py` | — | 常量、层级几何、算子指纹、版本标记（v1 的设计） |

## 实测数字（本次全球跑，2026-11-22 17Z）

| | |
|---|---|
| 耗时 | 144 s（反照率 20 s、18 带读取+编码 90 s、投影+WebP 34 s）|
| 峰值内存 | 3.12 GB（全是全球地表反照率那一趟）|
| 体积 | 23.88 MB（L0 0.33 + L1 4.65 + L2 16.74 + aux 2.16）|
| 云量 | 66.8%，τ p50 5.05 / p99 128.2，冰 30.1% |
| 门限 | phase 0.000%，τ 0.119%（最差行 1.9%），通过（默认影子模式，只记录）|
| 无反演 | 0.111%：有云却没有 τ 的像素，已在 `FLAG_NO_RETRIEVAL` 里标注，不是隐形的洞 |
| 封顶 | 1.61% 的像素 τ 停在 32.00 的夜间上限（极夜），flags 里可读 |

同一张码平面在区域跑和全球跑里投影出同一张 L1 面（分带只是读法，不是算法）。

## 关键决定（都已实测，见计划 §3.7）

- 产出**三维云场**，不是烘焙图片：云低频、光照实时，实测薄云一小时光照差 +24~27%。
- 金字塔 L0 256² / L1 1024² / L2 2048²；壁纸和应用默认吃 L1。
- τ 8 位 log，max\|ΔR\| = 0.0036，正好一个显示码；有损不安全（q=90 → 0.076）。
- 先编码再投影：发布的就是被测过的那张数组。
- 全球反照率必须在整幅上算：半幅加 24 行 halo 与整幅最多差 0.052 反照率（4.5% 的像素差超过一个码），因为 25 km 格网是被重新推断的。这一趟就是 3.1 GB 内存的来源，值得。
- WebP effort 取 method=5：和 method=6 同样字节（1024² tau 面 160.4 kB），CPU 是 1/6。

## v1 机制的迁移状态

完整性校验、`root.json`、版本标记、线上更新控制都在，逐条对照见计划 §11.8。
本轮补上了四条之前漏掉的：**未来时间戳夹取**（否则永久不发）、**本地+线上双源下界**、
**读取期间被改写就丢弃**（`--gcc-url`，退出码 4）、**占位 baseUrl 拒发**。
一处拿不到：Pages 不能逐文件设 `Cache-Control`，客户端轮询 `root.json` 要带缓存参数。

## 还没做的

1. **M0 门限**：现在只有 2 个本地文件的全幅实测（τ 0.137% / 0.186%）和 6 个远端文件的采样实测。`tools/gate_survey.py` 是仪器，阈值 1.05% 仍是 v1 借来的占位值，门默认影子模式 —— 换阈值前要先测出一批分布。
2. **发布实跑**：`ppv2.publish` 跑过 dry-run（45 个文件、单提交、`.nojekyll`），真推送到 gh-pages 还没跑过。
3. **`--skip-if-unchanged`** 的阈值（8 码）是猜的，代码里已经把与线上 L0 的编码差记进 `metrics.json`，等真数据来定。
