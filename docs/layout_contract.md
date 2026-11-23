counts[E]     索引 e∈[0,E)      值 c_e∈[0,TK]            int32
              生产：count pass                     消费：scan、负载统计
c'[E]         索引 e             值 ⌈c_e/B⌉·B∈[0,⌈TK/B⌉B]  int32
              生产：count+align        消费：scan
off[E+1]      索引 e∈[0,E]       值 ∈[0,TK']，off_0=0、off_E=TK'  int32
              生产：scan                           消费：permute写行位置、GEMM 段起点
perm[TK']     索引 p∈[0,TK')     值 = slot s∈[0,TK)，p≥实际分配数处为哨兵 TK  int32
              生产：scatter/gather pass             消费：unpermute把行写回 slot、对账
pos[T,K]      索引 (t,j)         值 = 物理行号∈[0,TK')   int32
              生产：permute = off(e_tj) + rank或由perm反推  消费：unpermute/combine
expert_ids[⌈TK'/B⌉]  索引 b      值 = 专家 id∈[0,E)，或 -1 表示inactive/非本rank  int32
              生产：scan同pass  消费：GEMM按块选权重

experts_ids = [
    [0, 1],
    [1, 2],
    [0, 2],
    [1, 2]
]
B = 4, E = 3, T = 4
counts = [2, 3, 3] 
c' = [4, 4, 4]
off = [0, 4, 8, 12]
perm = [0, 4, 8, 8, 1, 2, 6, 8, 3, 5, 7, 8]
pos = [
    [0, 4],
    [5, 8],
    [1, 9],
    [6, 10]
]
expert_ids = [0, 1, 2] (TK' + B - 1) // B
max_num_tokens_padded = TK + E(B - 1)

========================================================================
以下为 2026-11-21 补充: kernel 实现定下的三条通则
========================================================================

一、形状与分配的通则

所有中间缓冲区都按 capacity 分配, 真实长度只存在于 device 标量 tk_pad 里.

  capacity   = TK + E*(B-1)
  n_rows_max = ceil(capacity / B) * B

  counts[E]              E
  c'[E]                  E
  off[E+1]               E+1
  block_to_expert        ceil(capacity / B)          前 tk_pad/B 项有效
  perm                   n_rows_max                  前 tk_pad 项有效
  pos[T,K]               T*K
  tk_pad                 [1] int32, device

三个理由:
  1) 截断到真实长度需要 host 值, 也就是一次 D2H; 目标路径要求零同步
  2) CUDA Graph 捕获要求形状已知且固定
  3) 形状本来就是 host 元数据, 只有值能留在 device 上

推论: 任何"把缓冲区截断成真实长度"的调用点都必须显式付一次同步, 并且要
标明它属于调试路径或外部接口适配, 不能出现在热路径里. 测试里可以截断.

二、perm 与 pos 的段内顺序未定义

同一专家段内的行顺序由原子加法的完成次序决定, 而完成次序取决于:
  BLOCK_SIZE / grid / element-to-thread 映射 / num_warps

实测 (T=64,K=4,TK=256,E=16):
  BLOCK=32   grid=8   与升序不同
  BLOCK=64   grid=4   与升序不同
  BLOCK=256  grid=1   恰好等于升序
  BLOCK=512  grid=1   与升序不同

也就是说 grid=1 也不保证升序; "恰好等于升序"只是线程映射碰巧成立,
不可依赖, 换 Triton 版本或多卡形状都可能变.

允许未定义的理由:
  - 专家 MLP 对每一行独立计算, 行序不影响该行输出
  - combine 按 pos 取回, 并按 j 升序归约, 物理行号不进入求和顺序
  - 因此位级结果不受段内顺序影响

合法判据只有三类:
  1) 双射:   perm[perm < TK] 排序后等于 arange(TK)
  2) 段集合: 每段 perm[off_e : off_e + c_e] 的排序结果等于该专家的 slot 集合
  3) 自洽:   Xp[p] == X[perm[p] // K], 对 p < tk_pad 且 perm[p] < TK

禁止的判据: "perm 应等于某个具体数组"或"Xp 应逐元素等于参考实现".
这类断言依赖执行调度, 会在无关改动下变红.

若将来确实需要位级可重复的布局, 只能用有序 rank:
  rank(s) = |{ s' < s : e_{s'} = e_s }|
需要分段前缀和或搜索, 成本高一个量级, 属于为可重复性付费, 当前不做.

三、Layout.block_size 与自校验

reference/layout_padded.py 的 layout 增加 block_size 字段, 且只能由
build_layout 构造; 构造末尾调用 _self_check, 共九条:

  counts 长度等于 num_experts
  sum(counts) == T*K
  counts_aligned 全部是 B 的倍数
  sum(counts_aligned) == tk_pad
  offsets[0] == 0 且 offsets[-1] == tk_pad
  offsets 的差等于 counts_aligned
  tk_pad % B == 0
  perm 长度等于 tk_pad
  block_to_expert 长度等于 tk_pad // B

目的是让"数组与 B 不自洽"在构造时就报错, 而不是等数值对比时才发现.
手工构造 Layout 会绕过这些检查, 因此不允许手工构造.

四、build_perm 的接口与 workspace 契约

  build_perm(e_ids[T,K], off[E+1], cnt[E], tk_pad[1], n_rows_max,
             perm=None, pos=None) -> (perm[n_rows_max], pos[T,K])

  row(s) = off[e_s] + rank(s),  perm[row] = s,  pos[s] = row

契约:
  1) rank 是 workspace, 每次调用前必须为 0; 当前实现每次新建, 不复用
  2) perm 的 padding 槽必须是哨兵 TK; 调用方传入 perm 时要预填
  3) 段内顺序未定义, 见第二节
  4) off 必须是对齐后的 offsets, cnt 必须是未对齐的 counts, 二者来自同一次
     K2 输出; 混用两次结果会静默错位

五、成本 (结构性数字, 与机器无关)

配置: T=8192 K=8 E=64 B=64 H=2048 bf16
  TK=65536  tk_pad=67264  n_blocks_max=1087  n_rows_max=69568

  metadata 总量        532.8 KiB
    counts 256B + c' 256B + off 260B + map 4348B + perm 278272B + pos 262144B
  写放大 (capacity/真实) 67264 -> 69568 行, +3.4%
  Xp capacity 占用      271.8 MiB   (真实 262.8 MiB)
  搬运量 (读TK + 写tk_pad) 518.7 MiB
  kernel launch 数      5   (count, scan_a, scan_b, build_perm, permute)
  D2H                   0

计时: 测量时 4 张 A40 均为 100% 占用 (他人任务), 数据不可作为结论;
      需在独占窗口复测后再填, 记录 GPU 型号/驱动/时钟/其他进程.
