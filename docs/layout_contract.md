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
