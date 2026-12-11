scarf_v3.spz —— 3D 高斯泼溅（3DGS）示例资产
==========================================

文件（数值均为 2026-12-10 用脚本直接读自本文件）
  格式：SPZ（gzip 容器），文件头版本 3
  高斯数 180,345，球谐 4 阶，fractionalBits = 12，flags = 0x0（无扩展记录）
  文件大小 5,228,213 字节，解压后 16,591,756 字节
  sha256 6cb0cf5e84131b47be2d5297c94ecaa69f197266f2302d0dc9c4e5a50da7e13c
  md5（base64）R3kdb2OcgtknI6c0AOEVoQ==

来源与许可（2026-12-10 核对；只写核实到的事实，未核实项单列）

已核实
  1. 本文件与下面地址上的对象逐字节相同（下载后 cmp 一致，sha256、md5 相同；
     md5 也与该对象响应头里的 x-goog-hash 一致）：
       https://storage.googleapis.com/forge-dev-public/asundqui/radix/261015/spz/scarf_v3.spz
  2. 该地址出自 Radix 仓库（sparkjsdev/radix，提交 3239102）的 examples/spz/catalog.ts：
     第 1 行注释是 "CC0 samples from github.com/raymondyfei/SharedTestModels"，
     SPZ_ROOT 取上面的地址，"scarf-v3" 条目的 file 是 "scarf_v3.spz"
     （examples/spz/main.ts:184 把两者拼成完整地址）。
  3. SharedTestModels 仓库（https://github.com/raymondyfei/SharedTestModels ）的 LICENSE
     是 CC0 1.0 的法律文本，Statement of Purpose 与第 1–4 节齐全。与 Creative Commons
     官方 legalcode.txt 逐词比对有 6 处差异：缺开头的标题行；缺「非律师事务所」声明段；
     updated 对 successor；第 1 节 vii 条句尾少 "and any national implementations thereof"；
     第 4 节 b 条多一个 "whether"；末尾多一行官方链接。
     明细见仓库根目录 NOTICE 第 11 条。
  4. SharedTestModels 仓库里没有 scarf_v3.spz。仓库里的 scarf.spz（5,228,214 字节，
     git blob c2600048a7078a0389cdf01b01d4bf2ca9e32894）文件头是版本 4、高斯数 180,345。

未核实
  A. 本文件自身的许可。第 3 条的 LICENSE 属于 SharedTestModels 仓库，而本文件不在
     该仓库里（第 4 条）；说它是 CC0 的是 Radix 的目录注释（第 2 条）。
  B. 上游 scarf.spz 与本文件是否同一场景。已知的只有：高斯数相同、解压后长度相同
     （16,591,756 字节）、内容不同（版本 4 对 3）。

据此登记
  出处：SharedTestModels（经 Radix 示例镜像，间接出处）
  许可：CC0 1.0 Universal（https://creativecommons.org/publicdomain/zero/1.0/ ）
        依据第 2、3 条；未直接核实，见「未核实」A。
  若权利人提出异议，本项目将立即移除该文件并替换为可核实许可的样例。
