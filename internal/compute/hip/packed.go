//go:build hip && linux && amd64

package hip

import (
	"errors"
	"fmt"
	"runtime"
	"time"
	"unsafe"

	"github.com/ebitengine/purego"

	"github.com/dyike/perch/internal/compute"
)

// ProjectionTiming 强制在每个投影后同步，只在拆分耗时时启用。
type ProjectionTiming struct {
	HalfSlots                          int // 直接消费半精度激活的 Down 路由槽数。
	PairSlots, PairPadded              int // 融合路径的有效槽数和补齐后的总数。
	MMQSlots                           int // 三次投影中交给整数矩阵指令的槽数之和。
	Gate, Up, Activation, Down, Shared time.Duration
	Groups, Slots, Distinct, HotSlots  int
}

func (p *Packed) markProjection(d *time.Duration, start time.Time) error {
	if err := p.check("profile projection", p.mapped.sync(p.stream)); err != nil {
		return err
	}
	*d += time.Since(start)
	return nil
}

// TransferTiming 只统计主机调用耗时。同步等待可能包含队列中已有的 GPU 工作。
type TransferTiming struct {
	ExpertCopy, Wait time.Duration
	Copies, Syncs    int
}

const kvBytes = 2048 * 512 * 4

// Packed 直接使用量化权重。单线程同步调用，模型的稠密矩阵常驻，专家按需上传。
type Packed struct {
	flashDec                                                         flashDecodeKernels
	flashW8A8                                                        flashW8A8Kernels
	DisableFlashQ8                                                   bool
	DisableFlashW8A8                                                 bool
	DisableFlashGraph                                                bool
	FlashDirectStream                                                bool
	flashDecMixedValid                                               bool
	flashMapped                                                      []unsafe.Pointer
	flashSketch                                                      flashSketchHead
	gdn27                                                            denseGDNKernels
	attn27                                                           denseAttentionKernels
	denseStates                                                      []uintptr
	prefillIQ4                                                       uintptr
	DisablePackedEmbedding                                           bool
	DisableVerifyProjections                                         bool
	verifyRouter, verifyIndex                                        [2]uintptr
	draftScripts                                                     *compute.DraftScripts
	draftVocab                                                       draftVocabulary
	halfKV                                                           bool
	storeKV16, sparse16, paired16, verify16, tiles16, four16, pack16 uintptr
	projectRouter, projectIndex, packBF16                            uintptr
	narrowProjections                                                bool
	narrow                                                           matrixTiles
	verifyQ8                                                         [7]uintptr
	flashQ8                                                          [2][7]uintptr
	verifyQ81, verifyQ8Tiles, verifyQ8Small8                         uintptr
	mvBF16, verifyBF168, verifyF328                                  uintptr
	headQ64, headQ68, denseHead4                                     uintptr
	maskExtended, compactExtended, compactLocal                      uintptr
	compactMasks, compactFlash, valueFour                            uintptr
	screenCollect, screenSelect                                      uintptr
	screenPack, screenBound, screenScore, screenFloor, screenRepair  uintptr
	indexPair, indexCached, indexRadix, indexNarrow, indexTiled      uintptr
	indexPackDecode, indexDecode                                     uintptr
	verifyAttention, mergeAttention, indexFour                       uintptr
	flash4096                                                        uintptr
	flashSparse, flashSparse16                                       uintptr
	transposeKV, flashTiled, packGate                                uintptr
	panelGate                                                        [2]uintptr
	panels                                                           map[uintptr]uintptr
	panelPool                                                        uintptr
	valueTiles, maskSet, maskClear, flashPrefill, flashGate          uintptr
	maskLong, flashLong                                              uintptr
	bf16Block                                                        uintptr
	convQKV, convBoundary                                            uintptr
	group4, wideQKV, wideDraft, wideSwiGLU                           uintptr
	DisableAsyncAttention                                            bool // 对照测试时每层读回注意力写入系数。
	DisableIndexScreen                                               bool // 对照原始 FP32 打分和选块。
	DisableDecodeIndex                                               bool // 对照长上下文短批的原始索引打分。
	DisableIndexTiles                                                bool // 对照按查询顺序扫描全部历史键。
	DisableLongIndex                                                 bool // 测试长上下文选块的旧路径。
	DisableLongAttention                                             bool // 用于对照 4K 后的 FP32 路径。
	prefillEnd                                                       int
	TiledKV                                                          bool // 实验性 FP16 KV 分头布局。
	DisableFlashGrouped                                              bool // Reference Flash-Next experts with the same trunk precision.
	DisablePairedHeads                                               bool // 对照测试时每个波前只计算一个查询头。
	pairedHeads                                                      uintptr
	sequences                                                        [8]sequence
	active                                                           []*sequence
	flash                                                            flashState
	banks                                                            [11]attentionBank
	indexNorm, indexScore, indexSelect, sparseHeads                  uintptr
	copyGPU                                                          func(uintptr, uintptr, uintptr) int32
	DisableGate128                                                   bool   // 对照测试时由每个工作组计算 32 对门控和升维输出。
	DisableDenseK                                                    bool   // Compare direct and generic single-token K-quant projections.
	DisableIQ4MV                                                     bool   // Compare the scalar and packed IQ4 decode paths.
	DisableReuse, DisableShortMM                                     bool   // 验证阶段对照开关。
	disableInputReuse                                                bool   // 测试时分别打包 Gate、Up 输入，单独计算共享门。
	DisableDevicePairs                                               bool   // 对照测试时由 Go 收集预填充的专家槽号。
	DevicePairCalls                                                  uint64 // GPU 构造专家任务表的次数。
	MappedSyncs                                                      uint64 // 主机等待映射缓冲区可读写的次数，不含设备流之间的事件。

	clearBins, prefillRoutes, lastRoutes, compactPairs uintptr
	save16, load16, norm16, hcHalf, moeNorm            uintptr
	defer16, moeDefer, activatePack, hcWide            uintptr
	wideGate, wideDown                                 [2]uintptr
	compactWide                                        uintptr
	GufoPrefill                                        bool // 128 个专家槽共用一组权重。
	halfDown                                           [2]uintptr
	mixHalf                                            uintptr
	flashGufo                                          bool
	HalfOutput                                         bool
	devicePair, deviceDown, gate128                    [2]uintptr
	w8a8Partial                                        uintptr
	residualWide, residualFactors, hcFactors           uintptr
	DisableW8A8                                        bool
	WideInt8                                           bool // 仅对照 8 波前输出投影，整模长上下文暂未获益。
	packW8A8, w8a8, w8wide                             uintptr
	DisableInt8Tile                                    bool // 性能对照时退回每个波前处理 4 个位置、1 行权重。
	mixed                                              bool
	draftQ4                                            compute.PackedMatrix
	Probe                                              ActivationProbe
	probeQ8, projectionBuffer                          uintptr
	packInt8, dotInt8, fourInt8                        uintptr
	tileInt8                                           uintptr

	draftHan                                              []float32
	SplitDraft                                            bool // 数值、耗时对照时使用原来的主机拼接路径。
	DisableMoeNorm                                        bool
	DisableDeviceDraft                                    bool // 用于对照分批上传草稿残差。
	draftNorm, draftExtra, draftHalf, draftAdd, draftWMMA uintptr
	SplitDecodeExperts                                    bool // 单位置解码及多位置验证时保留分开投影，用于数值与性能对照。
	mvGate, mvDown                                        [2]uintptr
	pairGate, reuseGate, reuseDown                        [2]uintptr
	pairedRoutes                                          uintptr
	headQ6                                                [3]uintptr
	shortQ8                                               [3][3]uintptr
	fusedExpertCalls                                      uint64
	step                                                  decodeGraph
	decodeRoutes                                          uintptr
	checkpoint, extraCheckpoint                           uintptr
	verifyRows                                            uint32
	snapshots                                             [7]uintptr
	kv, indexAngles                                       uintptr
	indexAngleCapacity, indexAngleRows                    int
	*api
	side                                  sideQueue
	registered                            registeredExperts
	ParallelCopies                        bool            // 在映射区并行搬运未命中专家。
	Timing                                *TransferTiming // 仅在分项测量时设置。
	Projections                           *ProjectionTiming
	WMMA                                  bool // 仅预填充，使用半精度操作数和单精度累加。
	DotExperts                            bool // 将路由专家输入按 16 个数一组量化，用整数点积。
	SerialExperts                         bool // 对照测试时顺序执行共享专家和路由专家。
	deltaGates                            uintptr
	PairExperts                           bool // 试验半精度 Gate、Up 和 SwiGLU 融合。
	HalfDown                              bool // 融合激活直接写半精度，交给矩阵指令处理 Down。
	pairHalf, downHalf                    [2]uintptr
	pairInput, pairInputGate              uintptr
	flashInputGate, flashActivatePack     uintptr
	pairKernel                            [2]uintptr
	packX8, packSwiGLU                    uintptr
	routerBlock, router8, bf16Block8      uintptr
	dotDown, routeTop8                    uintptr
	pleGate, pleConv                      uintptr
	pleGate2560, pleConv2560              uintptr
	mixedTokens, mixedRows                int // 上一次 MixStreams 留在输入区的批大小和附加投影行数。
	hcReadyX                              uintptr
	hcReadyN                              int
	hcHasBF16                             bool
	hcW8A8X, hcW8A8Dst                    uintptr
	hcW8A8N                               int
	HostPLE                               bool // 对照实验保留原有的主机门控与卷积。
	MMQ                                   bool // 试验 16 个路由槽共用一块整数矩阵。
	mmq                                   [14]uintptr
	dotRoute                              [15]uintptr
	rotateHeads                           uintptr
	packHalf, packQ8                      uintptr
	tileMM                                [3]uintptr
	wmmaHCMix                             uintptr
	tiles                                 matrixTiles
	denseMVK                              [3]uintptr
	flashNextGateUp, flashNextDown        uintptr
	flashNextGate                         [2]uintptr
	flashNextLegacyGrid                   bool
	flashNextSparse                       uintptr
	flashNextSparse16, flashNextTiled     uintptr
	flashHeads16, flashSplit16            uintptr
	flashClear, flashScatter, flashJobs   uintptr
	flashSwiGLUPack                       uintptr
	flashMM, flashPanel                   [14]uintptr
	flashPackJobs                         uintptr
	flashPair                             [14]uintptr
	flashDown7, flashDown8                uintptr
	flashDownMixed7, flashDownMixed8      uintptr
	flashCombineMoe, flashCombineExact    uintptr
	flashDownHalf7, flashDownHalf8        uintptr
	flashMixHalf                          uintptr
	flashOrder, flashOrderedGate          uintptr
	flashOrderedDown, flashOrderedGateQ5  uintptr
	flashKeys                             uintptr
	flashRotate, flashHead, flashBatchMix uintptr
	flashHeads, flashSplit, flashRes      uintptr
	flashResPack, flashResCompact         uintptr
	flashHCCompact, flashInjectCompact    uintptr
	flashHCInject                         uintptr
	flashNextHC, flashNextAct             uintptr
	flashMixDown, flashHCMix              uintptr
	flashDualF32                          uintptr
	FlashRouterFP16                       bool
	flashRouterPanel, flashShortlist      uintptr
	flashRouterRefine                     uintptr
	flashInject4, flashRouter8            uintptr
	flashIndex8                           uintptr
	flashNextRoute                        uintptr
	flashNextDown51                       uintptr
	flashNextMix                          uintptr
	denseMVXS, denseMVNL                  uintptr
	densePanel                            [24][3]uintptr
	denseWide, denseExpand                [24]uintptr
	DisableDensePanel                     bool
	DisableFlashPanel                     bool
	DisableFlashPair                      bool
	denseWMMA                             [3]uintptr
	wmmaQ8, causalHeads                   uintptr
	mmQ8Pair, mmQ6Pair                    uintptr
	mmK                                   [3]uintptr
	mmQ8, mmF32, mmBF16                   uintptr
	SerialState                           bool // 对照模式，每个位置单独提交循环状态更新。
	VerifyGraphs                          bool
	verifyLaunches                        uint64
	Graphs                                bool // 实验选项，只在映射缓冲区上捕获残差混合和循环层。
	graph                                 graphCache
	stream                                uintptr
	mapped                                mappedBuffers
	special                               [15]uintptr
	denseQuant                            [24][4]uintptr // 分组内核以及 1、2、3 个位置的独立内核。
	shortDenseK                           [3][2]uintptr  // Q4_K..Q6_K × 2..3 个位置
	routed                                [15]uintptr
	argmax, draftMass, draftProbability   uintptr
	Generic                               bool // 仅用于对照通用投影内核。
	convHeads, headW8A8, headHalf         uintptr
	conv, normalize, halfWorkspace        uintptr
	residualNorm, addDelta                uintptr
	activateHC, mixHC                     uintptr
	swiglu, swigluHalf, mix               uintptr
	delta8, deltaFMA, deltaFMA2, deltaLDS uintptr
	gdnFMA                                bool
	delta, state, table                   uintptr
	resident                              residency
	pool, used, capacity                  uintptr
	experts                               map[*byte]uintptr
	Hits, Requests, Uploaded              uint64
	mod, fn, x, y, scratch                uintptr
	cache                                 map[*byte]uintptr
	uploadBytes                           func(uintptr, *byte, uintptr, int32) int32
	launch                                func(uintptr, uint32, uint32, uint32, uint32, uint32, uint32, uint32, uintptr, *unsafe.Pointer, uintptr) int32
	unload                                func(uintptr) int32
}

// 同一次投影最多 256 个不同专家，重复路由共享存储。
const scratchSize = 256 << 20
const workspace = maxTokens * 32768 // FP32，每个位置容纳 8 个专家及中间量。
const maxFloats = 248320

func OpenPacked(path string) (*Packed, error) {
	a, err := load()
	if err != nil {
		return nil, err
	}
	p := &Packed{api: a, cache: make(map[*byte]uintptr)}
	lib, err := purego.Dlopen("libamdhip64.so", purego.RTLD_NOW|purego.RTLD_LOCAL)
	if err != nil {
		return nil, err
	}
	defer purego.Dlclose(lib)
	var initHIP func(uint32) int32
	var loadModule func(*uintptr, string) int32
	var getFunction func(*uintptr, uintptr, string) int32
	for name, fn := range map[string]any{
		"hipStreamCreateWithFlags": &p.side.create, "hipEventCreateWithFlags": &p.side.newEvent, "hipEventRecord": &p.side.record, "hipStreamWaitEvent": &p.side.wait, "hipEventDestroy": &p.side.destroy,
		"hipStreamCreate": &p.graph.create, "hipStreamDestroy": &p.graph.destroy,
		"hipStreamBeginCapture": &p.graph.begin, "hipStreamEndCapture": &p.graph.end,
		"hipGraphInstantiate": &p.graph.instantiate, "hipGraphDestroy": &p.graph.release,
		"hipGraphExecDestroy": &p.graph.free, "hipGraphLaunch": &p.graph.launch,
		"hipHostRegister": &p.registered.register, "hipHostUnregister": &p.registered.unregister,
		"hipHostMalloc": &p.mapped.allocate, "hipHostGetDevicePointer": &p.mapped.address,
		"hipHostFree": &p.mapped.release, "hipStreamSynchronize": &p.mapped.sync,
		"hipMemGetInfo": &p.resident.info, "hipInit": &initHIP, "hipModuleLoad": &loadModule, "hipModuleGetFunction": &getFunction, "hipModuleUnload": &p.unload,
		"hipMemcpyDtoD": &p.copyGPU, "hipModuleLaunchKernel": &p.launch, "hipMemcpy": &p.uploadBytes,
	} {
		if err := bind(lib, name, fn); err != nil {
			return nil, err
		}
	}
	if err := p.check("hipInit", initHIP(0)); err != nil {
		return nil, err
	}
	if err := p.check("hipModuleLoad", loadModule(&p.mod, path)); err != nil {
		return nil, err
	}
	// 兼容旧版内核包。混合精度加载时检查三个整数内核，probe_q8 只供浮点对照测试。
	if getFunction(&p.pairInputGate, p.mod, "pair_input_gate") != 0 {
		p.pairInputGate = 0
	}
	if getFunction(&p.pairedHeads, p.mod, "paired_heads") != 0 {
		p.pairedHeads = 0
	}
	if getFunction(&p.lastRoutes, p.mod, "last_routes") != 0 {
		p.lastRoutes = 0
	}
	if getFunction(&p.verifyAttention, p.mod, "verify_attention") != 0 || getFunction(&p.mergeAttention, p.mod, "merge_attention") != 0 {
		p.verifyAttention, p.mergeAttention = 0, 0
	}
	if getFunction(&p.indexPair, p.mod, "index_pair") != 0 || getFunction(&p.indexCached, p.mod, "index_cached") != 0 {
		p.indexPair, p.indexCached = 0, 0
	}
	if getFunction(&p.screenPack, p.mod, "index_pack_l2") != 0 ||
		getFunction(&p.screenBound, p.mod, "index_bound") != 0 ||
		getFunction(&p.screenScore, p.mod, "index_screen") != 0 ||
		getFunction(&p.screenFloor, p.mod, "index_floor") != 0 ||
		getFunction(&p.screenRepair, p.mod, "index_repair16") != 0 ||
		getFunction(&p.screenCollect, p.mod, "index_collect") != 0 ||
		getFunction(&p.screenSelect, p.mod, "index_shortlist") != 0 {
		p.screenScore = 0
	}
	if getFunction(&p.indexPackDecode, p.mod, "index_pack_decode") != 0 ||
		getFunction(&p.indexDecode, p.mod, "index_decode") != 0 {
		p.indexDecode = 0
	}
	if getFunction(&p.indexTiled, p.mod, "index_pair_tiled") != 0 {
		p.indexTiled = 0
	}
	if getFunction(&p.indexNarrow, p.mod, "index_radix_narrow") != 0 {
		p.indexNarrow = 0
	}
	if getFunction(&p.indexRadix, p.mod, "index_radix") != 0 {
		p.indexRadix = 0
	}
	if getFunction(&p.indexFour, p.mod, "index_four") != 0 {
		p.indexFour = 0
	}
	if getFunction(&p.compactLocal, p.mod, "compact_local") != 0 {
		p.compactLocal = 0
	}
	if getFunction(&p.maskExtended, p.mod, "mask_set_extended") != 0 || getFunction(&p.compactExtended, p.mod, "compact_masks_extended") != 0 {
		p.maskExtended, p.compactExtended = 0, 0
	}
	if getFunction(&p.compactMasks, p.mod, "compact_masks") != 0 || getFunction(&p.valueFour, p.mod, "pack_value_four") != 0 || getFunction(&p.compactFlash, p.mod, "flash_prefill_compact") != 0 {
		p.compactFlash = 0
	}
	for i := range p.verifyQ8 {
		if getFunction(&p.verifyQ8[i], p.mod, fmt.Sprintf("verify_q8_%d", i+2)) != 0 {
			p.verifyQ8[i] = 0
		}
		for j, cols := range [...]int{2560, 6144} {
			if getFunction(&p.flashQ8[j][i], p.mod, fmt.Sprintf("flash_q8_%d_%d", cols, i+2)) != 0 {
				p.flashQ8[j][i] = 0
			}
		}
	}
	for name, fn := range map[string]*uintptr{
		"verify_q8_1": &p.verifyQ81, "verify_q8_tiles": &p.verifyQ8Tiles, "verify_q8_small8": &p.verifyQ8Small8,
		"mv_bf16": &p.mvBF16, "verify_bf16_8": &p.verifyBF168, "verify_f32_8": &p.verifyF328,
		"head4": &p.headQ64, "head8": &p.headQ68, "head27_q6_4": &p.denseHead4,
		"pair_gate_up_12": &p.pairGate[0], "pair_gate_up_13": &p.pairGate[1],
		"swiglu_half": &p.swigluHalf, "up_fused": &p.wideSwiGLU,
	} {
		if getFunction(fn, p.mod, name) != 0 {
			*fn = 0
		}
	}
	if getFunction(&p.maskLong, p.mod, "mask_set_long") != 0 || getFunction(&p.flashLong, p.mod, "flash_prefill_long") != 0 {
		p.maskLong, p.flashLong = 0, 0
	}
	if getFunction(&p.moeNorm, p.mod, "residual_moe") != 0 {
		p.moeNorm = 0
	}
	if getFunction(&p.prefillIQ4, p.mod, "prefill_iq4") != 0 {
		p.prefillIQ4 = 0
	}
	if getFunction(&p.defer16, p.mod, "residual_defer16") != 0 || getFunction(&p.moeDefer, p.mod, "residual_moe_defer") != 0 {
		p.defer16, p.moeDefer = 0, 0
	}
	if getFunction(&p.activatePack, p.mod, "hc_activate_pack") != 0 {
		p.activatePack = 0
	}
	if getFunction(&p.hcWide, p.mod, "wmma_hc_wide") != 0 {
		p.hcWide = 0
	}
	if getFunction(&p.deltaFMA, p.mod, "delta8_fma") != 0 {
		p.deltaFMA = 0
	}
	if getFunction(&p.deltaLDS, p.mod, "delta8_lds") != 0 {
		p.deltaLDS = 0
	}
	if getFunction(&p.deltaFMA2, p.mod, "delta8_fma2") != 0 {
		p.deltaFMA2 = 0
	}
	if getFunction(&p.flash4096, p.mod, "flash_prefill_4096") != 0 {
		p.flash4096 = 0
	}
	if getFunction(&p.transposeKV, p.mod, "transpose_sparse_kv") != 0 || getFunction(&p.flashTiled, p.mod, "flash_sparse_tiled") != 0 {
		p.transposeKV, p.flashTiled = 0, 0
	} else {
		p.TiledKV = true
	}
	if getFunction(&p.packGate, p.mod, "pack_gate_panel") != 0 || getFunction(&p.panelGate[0], p.mod, "panel_gate_12") != 0 || getFunction(&p.panelGate[1], p.mod, "panel_gate_13") != 0 {
		p.packGate = 0
	}
	if getFunction(&p.flashSparse, p.mod, "flash_sparse") != 0 || getFunction(&p.flashSparse16, p.mod, "flash_sparse_f16") != 0 {
		p.flashSparse, p.flashSparse16 = 0, 0
	}
	if getFunction(&p.valueTiles, p.mod, "pack_value_tiles") != 0 || getFunction(&p.maskSet, p.mod, "mask_set") != 0 || getFunction(&p.maskClear, p.mod, "mask_clear") != 0 || getFunction(&p.flashGate, p.mod, "flash_gate") != 0 || getFunction(&p.flashPrefill, p.mod, "flash_prefill") != 0 {
		p.flashPrefill = 0
	}
	if getFunction(&p.router8, p.mod, "router_block8") != 0 {
		p.router8 = 0
	}
	if getFunction(&p.bf16Block8, p.mod, "bf16_block8") != 0 {
		p.bf16Block8 = 0
	}
	if getFunction(&p.bf16Block, p.mod, "bf16_block") != 0 {
		p.bf16Block = 0
	}
	if getFunction(&p.convQKV, p.mod, "wmma_qkv_conv") != 0 || getFunction(&p.convBoundary, p.mod, "conv_boundary") != 0 {
		p.convQKV = 0
	}
	if getFunction(&p.wideDraft, p.mod, "wmma_draft_wide") != 0 {
		p.wideDraft = 0
	}
	if getFunction(&p.wideQKV, p.mod, "wmma_qkv") != 0 {
		p.wideQKV = 0
	}
	if getFunction(&p.group4, p.mod, "wmma_group4") != 0 {
		p.group4 = 0
	}
	if getFunction(&p.probeQ8, p.mod, "probe_q8") != 0 {
		p.probeQ8 = 0
	}
	if getFunction(&p.packInt8, p.mod, "probe_pack8") != 0 || getFunction(&p.dotInt8, p.mod, "probe_dot") != 0 {
		p.packInt8 = 0
	}
	for name, fn := range map[string]*uintptr{
		"wide_gate_12": &p.wideGate[0], "wide_gate_13": &p.wideGate[1],
		"wide_down_13": &p.wideDown[0], "wide_down_14": &p.wideDown[1],
		"residual_save16": &p.save16, "residual_load16": &p.load16,
		"residual_norm16": &p.norm16, "wmma_hc_half": &p.hcHalf,
		"compact_wide": &p.compactWide,
	} {
		if getFunction(fn, p.mod, name) != 0 {
			p.compactWide = 0
			break
		}
	}
	if getFunction(&p.halfDown[0], p.mod, "half_down_13") != 0 || getFunction(&p.halfDown[1], p.mod, "half_down_14") != 0 || getFunction(&p.mixHalf, p.mod, "mix_half") != 0 {
		p.mixHalf = 0
	}
	if getFunction(&p.residualFactors, p.mod, "residual_factors") != 0 || getFunction(&p.hcFactors, p.mod, "wmma_hc_factors") != 0 {
		p.residualFactors, p.hcFactors = 0, 0
	}
	if getFunction(&p.projectRouter, p.mod, "project_router") != 0 || getFunction(&p.projectIndex, p.mod, "project_index") != 0 || getFunction(&p.packBF16, p.mod, "pack_bf16") != 0 {
		p.projectRouter, p.projectIndex, p.packBF16 = 0, 0, 0
	}
	if getFunction(&p.convHeads, p.mod, "conv_heads") != 0 {
		p.convHeads = 0
	}
	if getFunction(&p.headW8A8, p.mod, "head_w8a8") != 0 {
		p.headW8A8 = 0
	}
	if getFunction(&p.headHalf, p.mod, "head_half") != 0 {
		p.headHalf = 0
	}
	if getFunction(&p.w8wide, p.mod, "w8a8_wide") != 0 {
		p.w8wide = 0
	}
	if getFunction(&p.w8a8Partial, p.mod, "w8a8_partial") != 0 {
		p.w8a8Partial = 0
	}
	if getFunction(&p.residualWide, p.mod, "residual_w8a8") != 0 {
		p.residualWide = 0
	}
	if getFunction(&p.packW8A8, p.mod, "pack_w8a8") != 0 || getFunction(&p.w8a8, p.mod, "w8a8") != 0 {
		p.w8a8 = 0
	}
	if getFunction(&p.tileInt8, p.mod, "int8_tile") != 0 {
		p.tileInt8 = 0
	}
	if getFunction(&p.fourInt8, p.mod, "probe_four") != 0 {
		p.fourInt8 = 0
	}
	// 精简版 ROCm 可能不带双精度数学库，保留原有的主机计算路径。
	for name, fn := range map[string]*uintptr{
		"clear_bins": &p.clearBins, "prefill_routes": &p.prefillRoutes,
		"device_pair_12": &p.devicePair[0], "device_pair_13": &p.devicePair[1],
		"device_down_13": &p.deviceDown[0], "device_down_14": &p.deviceDown[1],
	} {
		if getFunction(fn, p.mod, name) != 0 {
			p.prefillRoutes = 0
			break
		}
	}
	// 旧模块的槽表最多支持 1024 行。禁用旧设备路由，
	// 保留其他独立内核，历史对照仍可在 256 行以内使用旧 Down。
	if getFunction(&p.compactPairs, p.mod, "compact_pairs_4096") != 0 {
		p.compactPairs, p.prefillRoutes = 0, 0
	}
	if getFunction(&p.gate128[0], p.mod, "gate128_12") != 0 || getFunction(&p.gate128[1], p.mod, "gate128_13") != 0 {
		p.gate128 = [2]uintptr{}
	}
	if getFunction(&p.pairedRoutes, p.mod, "paired_routes") != 0 {
		p.pairedRoutes = 0
	}
	if getFunction(&p.decodeRoutes, p.mod, "decode_routes") != 0 {
		p.decodeRoutes = 0
	}
	if getFunction(&p.step.scaleFn, p.mod, "attention_scale") != 0 {
		p.step.scaleFn = 0
	}
	if getFunction(&p.deltaGates, p.mod, "delta_gates") != 0 {
		p.deltaGates = 0
	}
	for name, fn := range map[string]*uintptr{
		"ple_gate_2560": &p.pleGate2560, "ple_conv_2560": &p.pleConv2560,
		"ple_gate": &p.pleGate, "ple_conv": &p.pleConv,
		"pair_half_12": &p.pairHalf[0], "pair_half_13": &p.pairHalf[1], "down_13": &p.downHalf[0], "down_14": &p.downHalf[1],
		"pair_input": &p.pairInput, "pair_12": &p.pairKernel[0], "pair_13": &p.pairKernel[1],
		"mmq_12": &p.mmq[12], "mmq_13": &p.mmq[13],
		"router_block": &p.routerBlock, "route_top8": &p.routeTop8, "pack_x8": &p.packX8, "pack_swiglu": &p.packSwiGLU, "dot_13_down": &p.dotDown, "dot_12": &p.dotRoute[12], "dot_13": &p.dotRoute[13], "dot_14": &p.dotRoute[14],
		"route_12": &p.routed[12], "route_13": &p.routed[13], "route_14": &p.routed[14],
		"mv_gate_up_12": &p.mvGate[0], "mv_gate_up_13": &p.mvGate[1], "mv_down_13": &p.mvDown[0], "mv_down_14": &p.mvDown[1],
		"reuse_gate_up_12": &p.reuseGate[0], "reuse_gate_up_13": &p.reuseGate[1], "reuse_down_13": &p.reuseDown[0], "reuse_down_14": &p.reuseDown[1],
		"head1": &p.headQ6[0], "head2": &p.headQ6[1], "head3": &p.headQ6[2],
		"verify_router_2": &p.verifyRouter[0], "verify_router_3": &p.verifyRouter[1],
		"verify_index_2": &p.verifyIndex[0], "verify_index_3": &p.verifyIndex[1],
		"short_q8_2048_1": &p.shortQ8[0][0], "short_q8_4096_1": &p.shortQ8[1][0],
		"short_q8_2048_2": &p.shortQ8[0][1], "short_q8_2048_3": &p.shortQ8[0][2],
		"short_q8_4096_2": &p.shortQ8[1][1], "short_q8_4096_3": &p.shortQ8[1][2],
		"short_q8_8192_2": &p.shortQ8[2][1], "short_q8_8192_3": &p.shortQ8[2][2],
		"decode_advance": &p.step.advanceFn, "decode_embedding": &p.step.embedFn, "decode_ple": &p.step.pleFn, "decode_shift": &p.step.shiftFn, "decode_append": &p.step.appendFn, "decode_rotate_heads": &p.step.rotateFn, "decode_causal_heads": &p.step.causalFn,
		"df_capture": &p.flash.capture, "df_rope": &p.flash.rope, "df_conv": &p.flash.conv, "df_attn": &p.flash.attn, "df_top": &p.flash.top, "df_pick": &p.flash.pick,
		"store_kv_f16": &p.storeKV16, "sparse_heads_f16": &p.sparse16, "paired_heads_f16": &p.paired16, "verify_attention_f16": &p.verify16,
		"pack_value_tiles_f16": &p.tiles16, "pack_value_four_f16": &p.four16, "pack_half_f16": &p.pack16,
		"index_norm": &p.indexNorm, "index_score": &p.indexScore, "index_select": &p.indexSelect, "sparse_heads": &p.sparseHeads,
		"rotate_heads": &p.rotateHeads, "causal_heads": &p.causalHeads, "wmma_tile1": &p.tileMM[0], "wmma_tile2": &p.tileMM[1], "wmma_tile4": &p.tileMM[2], "wmma_hc_mix": &p.wmmaHCMix,
		"draft_norm": &p.draftNorm, "draft_extra": &p.draftExtra, "draft_half": &p.draftHalf, "draft_add": &p.draftAdd, "wmma_draft": &p.draftWMMA,
		"mm_q6k_pair": &p.mmQ6Pair, "mm_q4k": &p.mmK[0], "mm_q5k": &p.mmK[1], "mm_q6k": &p.mmK[2],
		"pack_q8": &p.packQ8, "pack_half": &p.packHalf, "wmma_q8": &p.wmmaQ8, "mm_q8_pair": &p.mmQ8Pair, "mm_q8": &p.mmQ8, "mm_f32": &p.mmF32, "mm_bf16": &p.mmBF16,
		"argmax": &p.argmax, "draft_mass": &p.draftMass, "draft_probability": &p.draftProbability,
		"conv_norm_slots7": &p.conv, "normalize_head": &p.normalize,
		"add_delta": &p.addDelta, "residual_norm": &p.residualNorm, "hc_activate": &p.activateHC, "hc_mix": &p.mixHC,
		"mv_f32": &p.special[0],
		"mv_q8":  &p.special[8], "mv_q4k": &p.special[12],
		"mv_q5k": &p.special[13], "mv_q6k": &p.special[14],
		"packed_mv": &p.fn, "delta_slots7": &p.delta, "delta8": &p.delta8,
		"swiglu": &p.swiglu, "mix_experts": &p.mix,
	} {
		if err := p.check("hipModuleGetFunction "+name, getFunction(fn, p.mod, name)); err != nil {
			p.Close()
			return nil, err
		}
	}
	for name, fn := range map[string]*uintptr{
		"gdn_q8_4_4":      &p.gdn27.q8,
		"verify_conv27_8": &p.gdn27.verifyConv8, "verify_conv27": &p.gdn27.verifyConv, "verify_delta27": &p.gdn27.verifyDelta,
		"flash_delta_to": &p.gdn27.deltaTo, "flash_gdn_input": &p.gdn27.input,
		"wmma_qkv_conv27": &p.gdn27.qkvConv, "conv_boundary27": &p.gdn27.boundary, "flash_next_head_pack": &p.gdn27.headPack,
		"delta27_three": &p.gdn27.triple, "delta27_three_rows8": &p.gdn27.tripleRows8,
		"conv_norm27": &p.gdn27.conv, "gates27": &p.gdn27.gates, "delta27": &p.gdn27.delta, "head27": &p.gdn27.head,
		"flash_next_sparse12_tiled": &p.flashNextTiled, "flash_next_sparse12": &p.flashNextSparse, "flash_next_sparse12_f16": &p.flashNextSparse16,
		"flash_next_indexed_heads_f16": &p.flashHeads16, "flash_next_indexed_split_f16": &p.flashSplit16,
		"fn_input_gate": &p.flashInputGate, "flash_activate_pack": &p.flashActivatePack,
		"fn_clear": &p.flashClear, "fn_scatter": &p.flashScatter, "fn_jobs64": &p.flashJobs,
		"fn_down_mixed_7": &p.flashDownMixed7, "fn_down_mixed_8": &p.flashDownMixed8, "fn_combine_moe": &p.flashCombineMoe,
		"fn_combine_exact": &p.flashCombineExact,
		"fn_down_half_7":   &p.flashDownHalf7, "fn_down_half_8": &p.flashDownHalf8, "fn_mix_half": &p.flashMixHalf,
		"fn_down_7": &p.flashDown7, "fn_down_8": &p.flashDown8, "fn_pair_12": &p.flashPair[12], "fn_pair_13": &p.flashPair[13],
		"fn_swiglu_pack": &p.flashSwiGLUPack,
		"fn_pack_jobs":   &p.flashPackJobs,
		"fn_panel_12":    &p.flashPanel[12], "fn_panel_13": &p.flashPanel[13],
		"fn_mm_7": &p.flashMM[7], "fn_mm_8": &p.flashMM[8], "fn_mm_12": &p.flashMM[12], "fn_mm_13": &p.flashMM[13],
		"flash_next_order": &p.flashOrder, "flash_ordered_gate": &p.flashOrderedGate,
		"flash_ordered_gate_q5k": &p.flashOrderedGateQ5, "flash_ordered_down_51x2": &p.flashOrderedDown,
		"flash_next_keys": &p.flashKeys, "flash_next_rotate": &p.flashRotate, "flash_next_head": &p.flashHead, "flash_next_batch_mix": &p.flashBatchMix,
		"flash_next_indexed_heads": &p.flashHeads, "flash_next_indexed_split": &p.flashSplit, "flash_next_residual": &p.flashRes,
		"flash_next_residual_compact": &p.flashResCompact, "flash_hc_compact": &p.flashHCCompact, "flash_inject_compact": &p.flashInjectCompact,
		"flash_hc_inject": &p.flashHCInject, "flash_next_residual_pack": &p.flashResPack,
		"flash_next_hc": &p.flashNextHC, "flash_next_activate": &p.flashNextAct,
		"flash_hc_mix": &p.flashHCMix, "flash_mix_down": &p.flashMixDown,
		"flash_dual_f32":     &p.flashDualF32,
		"flash_router_panel": &p.flashRouterPanel, "flash_shortlist": &p.flashShortlist, "fn_router_refine": &p.flashRouterRefine,
		"flash_index8": &p.flashIndex8, "flash_inject4": &p.flashInject4, "flash_router8": &p.flashRouter8,
		"flash_next_route":   &p.flashNextRoute,
		"flash_next_gate_12": &p.flashNextGate[0], "flash_next_gate_13": &p.flashNextGate[1], "flash_next_down_51": &p.flashNextDown51,
		"flash_next_gate_up": &p.flashNextGateUp, "flash_next_down": &p.flashNextDown, "mix_flash_next": &p.flashNextMix,
		"dense_mv_12": &p.denseMVK[0], "dense_mv_13": &p.denseMVK[1], "dense_mv_14": &p.denseMVK[2],
		"dense_mv_xs":   &p.denseMVXS,
		"dense_mv_nl":   &p.denseMVNL,
		"wmma_dense_12": &p.denseWMMA[0], "wmma_dense_13": &p.denseWMMA[1], "wmma_dense_14": &p.denseWMMA[2],
		"flash27_single": &p.attn27.flashSingle, "pack_v27_single": &p.attn27.packVSingle,
		"flash27_kv": &p.attn27.flash, "pack_v27": &p.attn27.packV,
		"flash27_pair": &p.attn27.flashPair, "pack_v27_pair": &p.attn27.packVPair,
		"split27_trio":  &p.attn27.splitTrio,
		"rotate27_keys": &p.attn27.rotateKeys,
		"rotate27":      &p.attn27.rotate, "heads27": &p.attn27.heads, "split27": &p.attn27.split,
		"rms27": &p.gdn27.rms, "add27": &p.gdn27.add,
	} {
		if getFunction(fn, p.mod, name) != 0 {
			*fn = 0
		}
	}
	p.loadFlashDecode(getFunction)
	p.loadFlashW8A8(getFunction)
	// Older modules launch two overlapping eight-head groups per KV head.
	// Never launch those kernels with the smaller packed grid.
	if p.flashNextSparse == 0 && p.flashNextSparse16 == 0 && p.flashNextTiled == 0 {
		p.flashNextLegacyGrid = true
		for name, fn := range map[string]*uintptr{
			"flash_next_sparse": &p.flashNextSparse, "flash_next_sparse_f16": &p.flashNextSparse16, "flash_next_sparse_tiled": &p.flashNextTiled,
		} {
			if getFunction(fn, p.mod, name) != 0 {
				*fn = 0
			}
		}
	}
	for _, kind := range []int{11, 12, 13, 14, 20, 23} {
		if getFunction(&p.denseExpand[kind], p.mod, fmt.Sprintf("pre27_%d", kind)) != 0 {
			p.denseExpand[kind] = 0
		}
		if getFunction(&p.denseWide[kind], p.mod, fmt.Sprintf("wide27_%d", kind)) != 0 {
			p.denseWide[kind] = 0
		}
		for i := range 3 {
			fn := &p.densePanel[kind][i]
			if getFunction(fn, p.mod, fmt.Sprintf("dense_panel_%d_%d", kind, 1<<i)) != 0 {
				*fn = 0
			}
		}
	}
	for _, kind := range []int{11, 20, 23} {
		for n := range p.denseQuant[kind] {
			name := fmt.Sprintf("dense_quant_%d", kind)
			if n > 0 {
				name += fmt.Sprintf("_%d", n)
			}
			if getFunction(&p.denseQuant[kind][n], p.mod, name) != 0 {
				p.denseQuant[kind][n] = 0
			}
		}
	}
	// 旧版模块仍可走原投影，Q6_K 双行沿用已有的 mm_q6k_pair。
	for k := range p.shortDenseK {
		for i := range p.shortDenseK[k] {
			if k == 2 && i == 0 {
				p.shortDenseK[k][i] = p.mmQ6Pair
				continue
			}
			name := fmt.Sprintf("dense_q%d_%d", k+4, i+2)
			if getFunction(&p.shortDenseK[k][i], p.mod, name) != 0 {
				p.shortDenseK[k][i] = 0
			}
		}
	}
	if err := p.check("hipMalloc", p.malloc(&p.scratch, scratchSize+10*workspace+tableBytes+30*(stateBytes+historyBytes))); err != nil {
		p.Close()
		return nil, err
	}
	p.x = p.scratch + scratchSize
	p.y = p.x + 4*workspace
	p.table = p.y + 4*workspace
	p.state = p.table + tableBytes
	p.halfWorkspace = p.state + checkpointBytes // 固定临时区，不能随回滚后的活动状态移动。
	return p, nil
}

func (p *Packed) Close() error {
	err := errors.Join(p.closeSide(), p.closeGraphs(), p.releaseExperts())
	if p.step.ple != 0 {
		err = errors.Join(err, p.check("free PLE", p.free(p.step.ple)))
		p.step.ple = 0
	}
	if p.step.host != nil {
		err = errors.Join(err, p.check("release decode buffers", p.mapped.release(p.step.host)))
		p.step.host = nil
	}
	if p.mapped.host != nil {
		err = errors.Join(err, p.check("sync mapped", p.mapped.sync(0)), p.check("free mapped", p.mapped.release(p.mapped.host)))
		p.mapped.host = nil
	}
	if p.mapped.expertHost != nil {
		err = errors.Join(err, p.check("free mapped experts", p.mapped.release(p.mapped.expertHost)))
		p.mapped.expertHost = nil
	}
	for _, host := range p.flashMapped {
		err = errors.Join(err, p.check("free flash mapped", p.mapped.release(host)))
	}
	p.flashMapped = nil
	if p.attn27.angles != 0 {
		err = errors.Join(err, p.check("free dense angles", p.free(p.attn27.angles)))
		p.attn27.angles = 0
	}
	for _, addr := range p.denseStates {
		err = errors.Join(err, p.check("release dense state", p.free(addr)))
	}
	p.denseStates = nil
	for _, addr := range p.cache {
		err = errors.Join(err, p.check("hipFree", p.free(addr)))
	}
	p.cache = nil
	if p.panelPool != 0 {
		err = errors.Join(err, p.check("release expert panels", p.free(p.panelPool)))
		p.panelPool, p.panels = 0, nil
	}
	p.draftQ4 = compute.PackedMatrix{}
	p.draftScripts, p.draftHan, p.draftVocab = nil, nil, draftVocabulary{}
	p.mixed = false
	if p.projectionBuffer != 0 {
		err = errors.Join(err, p.check("free projection buffer", p.free(p.projectionBuffer)))
		p.projectionBuffer = 0
	}
	if p.checkpoint != 0 {
		err = errors.Join(err, p.check("free checkpoint", p.free(p.checkpoint)))
		p.checkpoint = 0
	}
	if p.extraCheckpoint != 0 {
		err = errors.Join(err, p.check("free wide checkpoint", p.free(p.extraCheckpoint)))
		p.extraCheckpoint = 0
	}
	if p.flash.pool != 0 {
		err = errors.Join(err, p.check("free DFlash2", p.free(p.flash.pool)))
		p.flash.pool = 0
	}
	for i := range p.sequences {
		err = errors.Join(err, p.ReleaseSequence(i))
	}
	for i, b := range p.banks {
		if b.ptr != 0 {
			err = errors.Join(err, p.check("free attention bank", p.free(b.ptr)))
			p.banks[i] = attentionBank{}
		}
	}
	if p.indexAngles != 0 {
		err = errors.Join(err, p.check("free index angles", p.free(p.indexAngles)))
		p.indexAngles = 0
	}
	if p.kv != 0 {
		err = errors.Join(err, p.check("free KV", p.free(p.kv)))
		p.kv = 0
	}
	if p.narrow.pool != 0 {
		err = errors.Join(err, p.check("free narrow panels", p.free(p.narrow.pool)))
		p.narrow = matrixTiles{}
	}
	if p.tiles.pool != 0 {
		err = errors.Join(err, p.check("free Q8 tiles", p.free(p.tiles.pool)))
	}
	p.tiles = matrixTiles{}
	if p.pool != 0 {
		err = errors.Join(err, p.check("free experts", p.free(p.pool)))
		p.pool = 0
	}
	for _, addr := range p.resident.blocks {
		err = errors.Join(err, p.check("free expert block", p.free(addr)))
	}
	p.resident = residency{}
	p.experts = nil
	if p.scratch != 0 {
		err = errors.Join(err, p.check("free scratch", p.free(p.scratch)))
		p.scratch = 0
	}
	if p.mod != 0 {
		err = errors.Join(err, p.check("unload", p.unload(p.mod)))
		p.mod = 0
	}
	return err
}

func (p *Packed) PreparePacked(w []byte) error {
	if p.mod == 0 || len(w) == 0 {
		return fmt.Errorf("closed module or empty weight")
	}
	if _, ok := p.cache[&w[0]]; ok {
		return nil
	}
	var addr uintptr
	if err := p.check("allocate matrix", p.malloc(&addr, uintptr(len(w)))); err != nil {
		return err
	}
	if err := p.check("upload matrix", p.uploadBytes(addr, &w[0], uintptr(len(w)), hostToDevice)); err != nil {
		p.free(addr)
		return err
	}
	p.cache[&w[0]] = addr
	return nil
}

// Mul 的输入可由全部专家共享，或为每个专家提供一个向量。
func (p *Packed) Mul(w []byte, kind, cols, rows int, experts []int, x, y []float32) error {
	if p.mod == 0 || len(x) == 0 || len(x) > workspace || len(y) == 0 || len(y) > workspace {
		return errors.New("invalid packed buffers")
	}
	if err := p.writeInput(p.x, x); err != nil {
		return err
	}
	m := compute.PackedMatrix{Data: w, Kind: kind, Cols: cols, Rows: rows}
	if err := p.project(m, experts, p.x, p.y, len(x), len(y)); err != nil {
		return err
	}
	return p.readOutput(p.y, y)
}

// project 只提交 GPU 计算，输入和输出地址均属于当前设备工作区。
func (p *Packed) project(m compute.PackedMatrix, experts []int, x, y uintptr, nx, ny int) error {
	return p.projectInput(m, experts, x, y, nx, ny, nil)
}

func (p *Packed) projectInput(m compute.PackedMatrix, experts []int, x, y uintptr, nx, ny int, reuse *bool) error {
	w, kind, cols, rows := m.Data, m.Kind, m.Cols, m.Rows
	batch := max(1, len(experts))
	if p.mod == 0 || batch > 8*maxTokens || rows <= 0 || cols <= 0 || !validProjectionWidth(m, cols, len(experts) > 0) || rows > workspace || cols%32 != 0 || ny > workspace || ny != rows*batch || nx > workspace || (nx != cols && nx != cols*batch && !(batch%8 == 0 && nx == cols*(batch/8))) {
		return errors.New("invalid packed matrix dimensions")
	}
	var stride int
	switch kind {
	case 11, 20, 23:
		if len(experts) != 0 {
			return errors.New("dense quantization does not support expert routing")
		}
		return p.dense(m, x, y, 1, cols, rows)
	case 0:
		stride = cols * 4
	case 30:
		stride = cols * 2
	case 7:
		stride = cols / 32 * 24
	case 8:
		stride = cols / 32 * 34
	case 12, 13, 14:
		if cols%256 != 0 {
			return errors.New("invalid K block length")
		}
		stride = cols / 256 * map[int]int{12: 144, 13: 176, 14: 210}[kind]
	default:
		return fmt.Errorf("unsupported packed format %d", kind)
	}
	size := rows * stride
	if size > len(w) || size > 1<<31-1 {
		return errors.New("invalid weight length")
	}
	var addr uintptr
	if len(experts) == 0 {
		addr = p.cache[&w[0]]
		if addr == 0 {
			return errors.New("matrix not resident")
		}
	} else {
		if min(batch, 256)*size > scratchSize {
			return errors.New("expert batch exceeds scratch")
		}
		var ptrs [8 * maxTokens]uintptr
		grouped := batch >= 8*9 && kind >= 12 && kind <= 14 && !p.Generic && (nx == cols*batch || nx == cols*(batch/8))
		// 一次查表得到基址，避免每个路由槽都查询设备缓存。
		if block, ok := p.resident.whole[&w[0]]; ok && block.end-block.next == uintptr(len(w)) && grouped {
			for i, e := range experts {
				if e < 0 || e >= 256 || e >= len(w)/size {
					return errors.New("expert index out of bounds")
				}
				ptrs[i] = block.next + uintptr(e*size)
			}
			p.Requests += uint64(batch)
			p.Hits += uint64(batch)
			return p.groupedProject(m, experts, ptrs[:batch], x, y, stride, nx != cols*batch, reuse)
		}
		var staged [256]uintptr
		var pending [8 * maxTokens]int
		var jobs, temporary int
		for i, e := range experts {
			if e < 0 || e >= len(staged) || e >= len(w)/size {
				return errors.New("expert index out of bounds")
			}
			key := &w[e*size]
			p.Requests++
			if a := p.experts[key]; a != 0 {
				ptrs[i] = a
				p.Hits++
				continue
			}
			// 同一投影内的重复专家共用临时副本，不计入跨批缓存命中。
			if staged[e] != 0 {
				ptrs[i] = staged[e]
				continue
			}
			dst := p.scratch + uintptr(temporary*size)
			slot, err := p.expertSlot(uintptr(size))
			if err != nil {
				return err
			}
			keep := slot != 0
			if !keep && uintptr(size) <= p.registered.limit-p.registered.used {
				a, err := p.registerExpert(key, uintptr(size))
				if err != nil {
					return err
				}
				ptrs[i] = a
				continue
			}
			if !keep {
				temporary++
			}
			if keep {
				dst = slot
			}
			if !keep && p.mapped.stageExperts {
				m := &p.mapped
				if m.tables >= tableCount {
					return errors.New("expert staging areas exhausted")
				}
				dst = m.expertDevice + uintptr(m.tables*scratchSize+jobs*size)
				pending[jobs] = e
				jobs++
			} else {
				var start time.Time
				if p.Timing != nil {
					start = time.Now()
				}
				status := p.uploadBytes(dst, key, uintptr(size), hostToDevice)
				if p.Timing != nil {
					p.Timing.ExpertCopy += time.Since(start)
					p.Timing.Copies++
				}
				if err := p.check("upload expert", status); err != nil {
					return err
				}
			}
			if keep {
				p.experts[key] = dst
				p.used += uintptr(size)
			}
			p.Uploaded += uint64(size)
			ptrs[i] = dst
			staged[e] = dst
		}
		if jobs > 0 {
			p.stageMisses(w, size, pending[:jobs])
		}
		var err error
		if grouped {
			return p.groupedProject(m, experts, ptrs[:batch], x, y, stride, nx != cols*batch, reuse)
		}
		addr, err = p.expertTable(ptrs[:batch])
		if err != nil {
			return err
		}
	}
	if p.Probe != 0 && len(experts) == 0 {
		if done, err := p.probeMatrix(addr, &x, y, 1, cols, cols, rows, kind); done || err != nil {
			return err
		}
	}
	return p.launchProjection(addr, x, y, m, stride, nx, ny, batch, len(experts) > 0)
}
func (p *Packed) launchProjection(addr, x, y uintptr, m compute.PackedMatrix, stride, nx, ny, batch int, indirect bool) error {
	cols, rows, kind := m.Cols, m.Rows, m.Kind
	dims := [6]uint32{uint32(cols), uint32(stride), uint32(kind), uint32(rows), 0}
	if nx > cols {
		dims[4] = uint32(cols)
	}
	if indirect {
		dims[5] = 1
		if nx > cols && nx != cols*batch {
			dims[5] = 2
		}
	}
	args := [9]unsafe.Pointer{unsafe.Pointer(&addr), unsafe.Pointer(&x), unsafe.Pointer(&y)}
	for i := range dims {
		args[i+3] = unsafe.Pointer(&dims[i])
	}
	fn := p.fn
	gx := uint32(ny)
	if !p.Generic && cols%256 == 0 {
		if kind < len(p.special) && p.special[kind] != 0 {
			fn = p.special[kind]
			if !indirect && ny == rows {
				fn = p.shortProjection(fn, kind, cols, rows, 1)
				if !p.DisableDenseK && kind >= 12 && kind <= 14 && p.denseMVK[kind-12] != 0 &&
					(dense27Shape(kind, cols, rows) || cols == denseWidth && rows == maxFloats) {
					fn = p.denseMVK[kind-12]
				}
			}
		} else if kind == 30 && p.mvBF16 != 0 {
			fn = p.mvBF16
		}
		if !indirect && ny == rows && !p.DisableShortMM && kind == 8 && rows >= 2048 && rows%4 == 0 && x%16 == 0 && p.verifyQ81 != 0 {
			fn, gx = p.verifyQ81, uint32(rows/4)
		}
	}
	status := p.launch(fn, gx, 1, 1, 32, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	if err := p.check("packed_mv", status); err != nil {
		return err
	}
	return nil
}

// CacheExperts 保留最先访问的专家矩阵。空间耗尽后新矩阵走临时区，不驱逐已有项。
func (p *Packed) CacheExperts(bytes uintptr) error {
	if bytes == 0 || p.experts != nil || p.mod == 0 || p.registered.limit != 0 {
		return errors.New("invalid expert pool")
	}
	if err := p.check("allocate experts", p.malloc(&p.pool, bytes)); err != nil {
		return err
	}
	p.capacity = bytes
	p.experts = make(map[*byte]uintptr)
	return nil
}

const stateBytes = 32 * 128 * 128 * 4

// Delta 的 layer 是循环层序号，跳过了普通注意力层。
func (p *Packed) Delta(layer int, reset bool, input, output []float32) error {
	if p.mod == 0 || layer < 0 || layer >= 30 || len(input) != 8256 || len(output) != 4096 {
		return errors.New("invalid DeltaNet arguments")
	}
	if err := p.writeInput(p.x, input); err != nil {
		return err
	}
	if err := p.runDelta(layer, reset, p.x, p.y, p.x+8192*4, 1); err != nil {
		return err
	}
	return p.readOutput(p.y, output)
}

// EnableGDNFMA 仅切换宽批预填充。状态仍为 FP32，融合乘加会改变舍入。
func (p *Packed) EnableGDNFMA() error {
	if p.deltaFMA == 0 {
		return errors.New("rebuild HIP kernels for GDN FMA")
	}
	p.gdnFMA = true
	return nil
}

func (p *Packed) runDelta(layer int, reset bool, x, y, params uintptr, tokens uint32) error {
	// 预填充时每八个线程处理一行，单步解码沿用 32 线程版本。
	if p.gdnFMA && tokens >= 512 {
		// 每组四个波前合作加载四个词元，剩余 1..3 行在同一流接着更新状态。
		if p.deltaLDS != 0 && (tokens%4 == 0 || p.deltaFMA2 != 0) {
			full := tokens &^ 3
			if err := p.launchDelta(p.deltaLDS, 128, 128, layer, reset, x, y, params, full); err != nil || full == tokens {
				return err
			}
			offset := uintptr(full) * 4
			return p.launchDelta(p.deltaFMA2, 512, 32, layer, false,
				x+offset*12288, y+offset*4096, params+offset*64, tokens-full)
		}
		if p.deltaFMA2 != 0 {
			return p.launchDelta(p.deltaFMA2, 512, 32, layer, reset, x, y, params, tokens)
		}
		return p.launchDelta(p.deltaFMA, 1024, 32, layer, reset, x, y, params, tokens)
	}
	if tokens > 8 && (p.verifyRows == 0 || p.verifyRows > 8) {
		return p.launchDelta(p.delta8, 1024, 32, layer, reset, x, y, params, tokens)
	}
	return p.launchDelta(p.delta, 4096, 32, layer, reset, x, y, params, tokens)
}

func (p *Packed) launchDelta(fn uintptr, groups, threads uint32, layer int, reset bool, x, y, params uintptr, tokens uint32) error {
	state := p.state + uintptr(layer)*stateBytes
	var clearState uint32
	if reset {
		clearState = 1
	}
	backup := p.snapshotRows(tokens, uintptr(layer)*stateBytes)
	args := [6 + 7]unsafe.Pointer{unsafe.Pointer(&state), unsafe.Pointer(&x), unsafe.Pointer(&y), unsafe.Pointer(&clearState), unsafe.Pointer(&params), unsafe.Pointer(&tokens)}
	for i := range backup {
		args[len(args)-len(backup)+i] = unsafe.Pointer(&backup[i])
	}
	status := p.launch(fn, groups, 1, 1, threads, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	if err := p.check("delta", status); err != nil {
		return err
	}
	return nil
}

// nil 表示前一个 MixStreams 已经将主向量写在输入区。
func (p *Packed) mixInput(x []float32, tokens, rows int) error {
	if x == nil {
		if p.mixedTokens != tokens || p.mixedRows != rows {
			return errors.New("missing device mix input")
		}
		p.mixedTokens, p.mixedRows = 0, 0
		if p.step.recording {
			return nil
		}
		// 循环层只消费上一项留下的投影，参数有独立地址，无需交还主机。
		if rows == 64 && p.mapped.pending && !p.Graphs && p.stream == 0 && p.WMMA && p.deltaGates != 0 {
			return nil
		}
		return p.beginInput()
	}
	return p.writeInput(p.x, x)
}

// Experts 串联路由专家和共享专家。复用当前流的执行顺序，中途无需读回激活值。
func (p *Packed) Experts(w compute.ExpertWeights, ids []int, weights, x, y []float32) error {
	const width = 2048
	const count = 8
	tokens := len(y) / width
	if p.mod == 0 || tokens < 1 || tokens > maxTokens || len(y) != width*tokens || len(ids) != count*tokens || len(weights) != len(ids) || (x != nil && len(y) != len(x)) {
		return errors.New("invalid expert inputs")
	}
	// x 区存输入和路由权重。y 区依次存 8 份输出、共享输出、共享门和两份中间值。
	coeff := p.x + uintptr(4*len(y))
	parts := p.y
	shared := parts + uintptr(4*len(y)*count)
	scalar := shared + uintptr(4*len(y))
	deviceRoute := w.Next != nil && w.Next.DeviceRoute
	if deviceRoute && (tokens <= 8 || p.verifyRows > 8) {
		if err := p.routeTables(w.Routed, tokens, coeff); err != nil {
			return err
		}
	} else if !deviceRoute {
		if err := p.mixInput(x, tokens, 256); err != nil {
			return err
		}
		if err := p.writeInput(coeff, weights); err != nil {
			return err
		}
	}
	if deviceRoute && (tokens <= 8 || p.verifyRows > 8) && !p.SplitDecodeExperts && !p.Generic && p.Projections == nil && decodeExpertShape(w) {
		if err := p.decodeExperts(w, parts, tokens); err != nil {
			return err
		}
		return p.finishExperts(w, y, time.Time{}, false)
	}
	// 从 64 行开始填充对齐。更短的批次保留紧凑布局，非对齐共享专家 Down 继续使用 FP32 输入。
	gate := scalar + uintptr(4*tokens)
	if tokens >= 64 {
		gate = (gate + 15) &^ 15
	}
	// 单请求贪心预填充只消费末层最后一行。MTP 和合批需要全部位置。
	lastOnly := deviceRoute && tokens > 8 && len(w.Next.Last) == 8192 && p.lastRoutes != 0 && !p.step.recording
	var gateWeight uintptr
	if g := w.SharedGate; deviceRoute && tokens >= 96 && p.GufoPrefill && !p.disableInputReuse && p.pairInputGate != 0 && g.Kind == 0 && g.Rows == 1 && g.Cols == width && len(g.Data) >= width*4 {
		gateWeight = p.cache[&g.Data[0]]
	}
	ffn := func(f compute.ExpertFFN, ids []int, out, gate uintptr) error {
		if deviceRoute && tokens > 8 && len(ids) > 0 {
			down := p.deviceDown
			if p.useHalfOutput(tokens, lastOnly) {
				down = p.halfDown
				if p.GufoPrefill && p.compactWide != 0 {
					down = p.wideDown
				}
			}
			return p.devicePairs(f, tokens, coeff, gate, out, lastOnly, down, gateWeight, scalar)
		}
		batch := max(tokens, len(ids))
		table := p.table
		packed := false
		var sharedInput densePacking
		proj := func(m compute.PackedMatrix, x, y uintptr, nx, ny int) error {
			if len(ids) == 0 {
				return p.denseWith(m, x, y, tokens, nx/tokens, ny/tokens, &sharedInput)
			}
			if deviceRoute {
				addr := table
				table += uintptr(len(ids) * 8)
				return p.launchProjection(addr, x, y, m, len(m.Data)/256/m.Rows, nx, ny, batch, true)
			}
			return p.projectInput(m, ids, x, y, nx, ny, &packed)
		}
		hidden := f.Gate.Rows
		if hidden <= 0 || hidden > 8192 || hidden%32 != 0 || f.Gate.Cols != width || f.Up.Cols != width || f.Down.Cols != hidden || f.Down.Rows != width {
			return errors.New("invalid expert projection")
		}
		n := hidden * batch
		up := gate + uintptr(4*n)
		if up+uintptr(4*n) > p.y+4*workspace {
			return errors.New("expert workspace too small")
		}
		measure := p.Projections != nil && len(ids) > 0
		var start time.Time
		if measure {
			var counts [256]int
			for _, id := range ids {
				if id < 0 || id >= len(counts) {
					return errors.New("invalid expert")
				}
				counts[id]++
			}
			for _, c := range counts {
				if c > 0 {
					p.Projections.Distinct++
					if c >= 16 {
						p.Projections.HotSlots += c
					}
				}
			}
			p.Projections.Slots += len(ids)
			start = time.Now()
		}
		var plan downPlan
		fused := false
		if (p.PairExperts || p.HalfDown) && len(ids) >= 8*9 && !p.Generic && p.WMMA && p.DotExperts {
			var err error
			fused, err = p.pairedGate(f, ids, p.x, gate, &plan)
			if err != nil {
				return err
			}
		}
		if fused {
			// 融合耗时记入 Gate。
			if measure {
				if err := p.markProjection(&p.Projections.Gate, start); err != nil {
					return err
				}
				start = time.Now()
			}
		} else {
			if err := proj(f.Gate, p.x, gate, len(y), n); err != nil {
				return err
			}
			if measure {
				if err := p.markProjection(&p.Projections.Gate, start); err != nil {
					return err
				}
				start = time.Now()
			}
			if err := proj(f.Up, p.x, up, len(y), n); err != nil {
				return err
			}
			if measure {
				if err := p.markProjection(&p.Projections.Up, start); err != nil {
					return err
				}
				start = time.Now()
			}
			// Gate、Up 共享输入。切换到 Down 时仅在激活已直接量化或直接打包半精度面板后复用。
			packed = p.DotExperts && !p.Generic && len(ids) >= 8*9 && dotDownShape(f.Down)
			sharedInput = unpackedInput
			if !packed && len(ids) == 0 && gate%16 == 0 && p.swigluHalf != 0 && !p.disableInputReuse && p.verifyRows == 0 && p.WMMA && tokens > 8 && width >= 256 && f.Down.Kind == 8 && len(f.Down.Data) > 0 && p.tiles.weights[tileKey{p.cache[&f.Down.Data[0]], width, hidden}] != 0 {
				tiles := 1
				if tokens >= 32 && width >= 1024 {
					tiles = 2
					if (tokens >= 128 && width >= 8192 && hidden >= 2048) || (tokens >= 256 && hidden == 4096 && width >= 2048) {
						tiles = 4
					}
				}
				panels := uint32(((tokens+15)/16 + tiles - 1) / tiles * tiles)
				tmp := p.halfWorkspace
				if p.stream != 0 && p.stream == p.side.stream {
					tmp += workspace + workspace/2
				}
				cols, rows := uint32(hidden), uint32(tokens)
				shArgs := [5]unsafe.Pointer{unsafe.Pointer(&gate), unsafe.Pointer(&up), unsafe.Pointer(&tmp), unsafe.Pointer(&cols), unsafe.Pointer(&rows)}
				status := p.launch(p.swigluHalf, cols/32, panels, 1, 32, 1, 1, 0, p.stream, &shArgs[0], 0)
				runtime.KeepAlive(shArgs)
				if err := p.check("swiglu_half", status); err != nil {
					return err
				}
				sharedInput = packedFP16
			} else {
				fn := p.swiglu
				if packed {
					fn = p.packSwiGLU
				}
				values := p.halfWorkspace
				stats := values + workspace
				args := [4]unsafe.Pointer{unsafe.Pointer(&gate), unsafe.Pointer(&up), unsafe.Pointer(&values), unsafe.Pointer(&stats)}
				status := p.launch(fn, uint32(n/32), 1, 1, 32, 1, 1, 0, p.stream, &args[0], 0)
				runtime.KeepAlive(args)
				if err := p.check("swiglu", status); err != nil {
					return err
				}
			}
			if measure {
				if err := p.markProjection(&p.Projections.Activation, start); err != nil {
					return err
				}
				start = time.Now()
			}
		}
		if plan.kernel != 0 {
			if err := p.projectHalf(plan, gate, out, len(ids)); err != nil {
				return err
			}
		} else if err := proj(f.Down, gate, out, n, width*batch); err != nil {
			return err
		}
		if measure {
			return p.markProjection(&p.Projections.Down, start)
		}
		return nil
	}
	sharedFFN := func(buf uintptr) error {
		if err := ffn(w.Shared, nil, shared, buf); err != nil {
			return err
		}
		if gateWeight != 0 {
			return nil
		}
		return p.dense(w.SharedGate, p.x, scalar, tokens, width, 1)
	}
	// 共享专家只读主向量，使用独立缓冲区。设备路由时通过事件等待主向量就绪。
	overlap := !p.SerialExperts && p.DotExperts && p.WMMA && tokens >= 32 && p.mapped.active && p.stream == 0 && !p.Graphs && w.Routed.Gate.Rows == 512 && w.Shared.Gate.Rows == 512
	if overlap {
		// 128 行描述符包含尾块。短批的补齐空间可能超过原始槽数。
		routedBytes := 8 * 512 * len(ids)
		if deviceRoute && p.GufoPrefill && p.compactWide != 0 && p.useHalfOutput(tokens, lastOnly) {
			routedBytes = max(routedBytes, widePairTiles(len(ids))*128*512*2)
		}
		if err := p.startSide(deviceRoute, func() error { return sharedFFN(gate + uintptr(routedBytes)) }); err != nil {
			return err
		}
	}
	if err := ffn(w.Routed, ids, parts, gate); err != nil {
		if overlap {
			return errors.Join(err, p.joinSide())
		}
		return err
	}

	var sharedStart time.Time
	if p.Projections != nil {
		sharedStart = time.Now()
	}
	if overlap {
		if err := p.joinSide(); err != nil {
			return err
		}
	} else if err := sharedFFN(gate); err != nil {
		return err
	}
	return p.finishExperts(w, y, sharedStart, lastOnly)
}

// EnableGufoPrefill requires the companion kernels from the same module.
func (p *Packed) EnableGufoPrefill() error {
	if p.compactWide == 0 || p.prefillRoutes == 0 || p.mixHalf == 0 {
		return errors.New("Gufo prefill requires updated HIP kernels, run scripts/build-quant")
	}
	p.GufoPrefill = true
	return nil
}

func (p *Packed) useHalfOutput(tokens int, lastOnly bool) bool {
	return p.verifyRows == 0 && (p.HalfOutput || p.GufoPrefill) && tokens > 8 && !lastOnly && p.mixHalf != 0
}

func (p *Packed) finishExperts(w compute.ExpertWeights, y []float32, sharedStart time.Time, lastOnly bool) error {
	const width = 2048
	tokens := len(y) / width
	deviceRoute := w.Next != nil && w.Next.DeviceRoute
	parts, coeff := p.y, p.x+uintptr(4*len(y))
	shared := parts + uintptr(4*len(y)*8)
	scalar := shared + uintptr(4*len(y))
	var skip uintptr
	if lastOnly {
		// 每行 8 个专家，各自有一个权重和 2048 个输出，另有一份共享输出和门值。
		skip = uintptr(tokens-1) * 4
		parts += skip * 8 * width
		coeff += skip * 8
		shared += skip * width
		scalar += skip
		tokens = 1
	}
	mix, groups := p.mix, uint32(width/32)
	if deviceRoute && p.useHalfOutput(tokens, lastOnly) {
		if p.GufoPrefill && p.moeNorm != 0 && !p.DisableMoeNorm && tokens%32 == 0 && w.Next.NextMixer && len(w.Next.Last) == 0 && p.Projections == nil && p.stream == 0 && !p.Graphs && w.Next.DeviceScale {
			w.Next.PendingMix = true
			w.Next.Source = compute.ExpertDelta
			return p.deferDelta()
		}
		mix, groups = p.mixHalf, width/32/16
	}
	if err := p.launchPairMix(mix, groups, tokens, parts, coeff, shared, scalar); err != nil {
		return err
	}
	if p.Projections != nil {
		if err := p.markProjection(&p.Projections.Shared, sharedStart); err != nil {
			return err
		}
	}
	if w.Next != nil && (deviceRoute || w.Next.DeviceFinal) && len(w.Next.Last) > 0 && !p.step.recording {
		// 末层无需再回传门控和专家增量，直接取出合并后的残差。
		residual, scale := p.x+2*workspace+skip*8192, p.deviceCoefficients()+skip*4
		if !deviceRoute {
			if len(w.Next.Scale) != tokens*4 || len(w.Next.Last) != tokens*8192 {
				return errors.New("invalid final residual buffers")
			}
			if err := p.writeInput(scale, w.Next.Scale); err != nil {
				return err
			}
		}
		args := [3]unsafe.Pointer{unsafe.Pointer(&residual), unsafe.Pointer(&shared), unsafe.Pointer(&scale)}
		status := p.launch(p.addDelta, uint32(tokens*8192/32), 1, 1, 32, 1, 1, 0, p.stream, &args[0], 0)
		runtime.KeepAlive(args)
		if err := p.check("final residual", status); err != nil {
			return err
		}
		last := w.Next.Last
		if w.Next.KeepDraft && !p.DisableDeviceDraft && deviceRoute && skip == 0 && len(last) == tokens*8192 && p.UseDraftMix() {
			last = last[len(last)-8192:]
			w.Next.DraftReady = true
		}
		return p.readOutput(residual+uintptr((tokens*8192-len(last))*4), last)
	}
	if w.Next != nil {
		w.Next.Source = compute.ExpertDelta
		return p.deferDelta()
	}
	return p.readOutput(shared, y)
}

// MixStreams 把四路归一化后的残差合成一条。输出层不需要额外的四个写回系数。
func (p *Packed) MixStreams(down, up, router compute.PackedMatrix, x, out []float32, state *compute.ResidualBatch) error {
	return p.mixStreams(down, up, router, x, out, state, false, 0)
}

func (p *Packed) mixStreams(down, up, router compute.PackedMatrix, x, out []float32, state *compute.ResidualBatch, draft bool, deviceRows int) error {
	dense := p.dense
	if draft {
		dense = p.draftDense
	}
	const width = 2048
	const bottleneck = 256
	tokens := len(x) / (4 * width)
	if deviceRows > 0 {
		tokens = deviceRows
	}
	keep := state != nil && state.KeepInput
	projected := compute.MixProjectionSize(router.Rows, keep)
	// 主干输出头只有 256 行，不产生写回系数。允许一次验证最多 8 行。
	invalidHead := down.Rows == bottleneck && tokens > 1 && (tokens > 8 && uint32(tokens) != p.verifyRows || state != nil || draft || router.Rows != 0)
	if p.mod == 0 || tokens < 1 || tokens > maxTokens || deviceRows == 0 && len(x) != 4*width*tokens || down.Cols != 4*width || up.Cols != bottleneck || invalidHead || (down.Rows != bottleneck && down.Rows != bottleneck+4) || deviceRows == 0 && len(out) != (width+down.Rows-bottleneck+projected)*tokens {
		return errors.New("invalid residual mix dimensions")
	}
	p.mixedTokens, p.mixedRows = 0, 0
	p.hcReadyX, p.hcReadyN, p.hcHasBF16 = 0, 0, false
	p.hcW8A8X, p.hcW8A8N, p.hcW8A8Dst = 0, 0, 0
	if keep && router.Rows == 0 && !p.DevicePrefill() {
		return errors.New("missing projection for device mix input")
	}
	normalized, mixed := p.x, p.y
	if keep {
		// 预留输入区开头给下一层。归一化、增量、系数、权重共用前半个工作区。
		normalized += uintptr(4 * tokens * width)
		mixed = p.x
	}
	var routeAddr uintptr
	if router.Rows != 0 {
		if down.Rows != 260 || (router.Rows != 256 && router.Rows != 64) || router.Cols != width || len(router.Data) == 0 {
			return errors.New("invalid residual router")
		}
		routeAddr = p.cache[&router.Data[0]]
		if routeAddr == 0 {
			return errors.New("router not resident")
		}
	}
	if len(down.Data) == 0 || len(up.Data) == 0 {
		return errors.New("empty mix weight")
	}
	z := p.y + uintptr(4*tokens*(width+down.Rows-bottleneck))
	upPanel := p.tiles.weights[tileKey{p.cache[&up.Data[0]], 4 * width, bottleneck}]
	tiledMix := p.verifyRows == 0 && p.WMMA && p.wmmaHCMix != 0 && up.Kind == 8 && tokens > 8 && upPanel != 0 && down.Rows%4 == 0 && z%16 == 0
	var fusedPanel, normWeight uintptr
	// 残差内核只写真实行。尾块单独限制读取范围，旧模块仍走分开打包。
	projection := p.w8a8
	if tokens%32 != 0 {
		// 短批复测没有稳定收益，保留原路径。
		projection = 0
		if tokens >= 512 {
			projection = p.w8a8Partial
		}
	}
	if state != nil && p.useWideInt8(tokens) && p.residualWide != 0 && projection != 0 && down.Kind == 8 && p.stream == 0 && !p.Graphs {
		fusedPanel = p.tiles.weights[tileKey{p.cache[&down.Data[0]], down.Rows, down.Cols}]
	}
	// 只有两个内核配套且归一化权重常驻时，才能用每行一个系数代替完整向量。
	fn := p.residualNorm
	if fusedPanel != 0 {
		fn = p.residualWide
		if tiledMix && p.residualFactors != 0 && p.hcFactors != 0 && len(state.NormBytes) == 8192*4 {
			normWeight = p.cache[&state.NormBytes[0]]
			if normWeight != 0 {
				fn = p.residualFactors
			}
		}
	}
	// 在专家输出和下一次混合之间保存 BF16。最后一层及 PLE 仍使用 FP32。
	// 保持原有精度边界，非整块继续用 FP32 残差。
	halfNorm := tokens%32 == 0 && p.GufoPrefill && p.mapped.active && fusedPanel != 0 && tiledMix
	if halfNorm {
		normWeight = 0
		normalized = p.scratch + scratchSize
		fn = p.norm16
		if state.BF16 {
			fn = p.load16
		} else if state.Source == compute.ExpertDelta && len(state.Last) == 0 {
			fn = p.save16
		}
	}
	if state != nil {
		wideRoute := tokens > 8 && p.mixed && p.WMMA && p.HalfDown && p.DotExperts &&
			!p.Generic && !p.DisableDevicePairs && p.prefillRoutes != 0 && p.stream == 0 &&
			!p.step.recording && p.Projections == nil && p.mapped.active && !p.Graphs && len(p.resident.whole) >= 40*3
		canDefer := halfNorm && state.BF16 && !state.PendingMix && state.Source == compute.SavedDelta &&
			state.DeviceRoute && keep && router.Rows == 256 && state.NextMixer && len(state.Last) == 0 &&
			wideRoute && p.useHalfOutput(tokens, false) && !p.DisableMoeNorm &&
			p.moeNorm != 0 && p.defer16 != 0 && p.moeDefer != 0
		if state.PendingMix {
			state.PendingMix = false
			if state.Deferred {
				state.Deferred = false
				fn = p.moeDefer
			} else if fn == p.save16 {
				fn = p.moeNorm
			} else {
				shared := p.y + uintptr(tokens*8*2048*4)
				if err := p.launchPairMix(p.mixHalf, 4, tokens, p.y, p.x+uintptr(tokens*2048*4), shared, shared+uintptr(tokens*2048*4)); err != nil {
					return err
				}
			}
		} else if canDefer {
			fn = p.defer16
		}
		if state.BF16 && !halfNorm {
			return errors.New("inconsistent BF16 residual path")
		}
		if err := p.residual(state, tokens, normalized, fn); err != nil {
			return err
		}
		state.Deferred = halfNorm && fn == p.defer16
		state.BF16 = halfNorm && (fn == p.save16 || fn == p.moeNorm || fn == p.defer16 || fn == p.moeDefer)
	} else if !draft {
		if err := p.writeInput(p.x, x); err != nil {
			return err
		}
	}
	// 仅捕获固定地址的投影、混合与路由。状态快照会交换地址，留在图外。
	verify := p.VerifyGraphs && !p.Graphs && !p.Generic && !draft && keep && p.mapped.active &&
		tokens >= 2 && tokens <= 8 && p.verifyRows == uint32(tokens) && p.stream == 0 && !p.step.recording &&
		p.Probe == 0 && p.Timing == nil && p.Projections == nil && len(p.active) == 0
	if err := p.replay(graphKey{verify: verify, keepInput: keep, router: routeAddr, tokens: tokens, first: p.cache[&down.Data[0]], second: p.cache[&up.Data[0]]}, func() error {
		// 工作区按批次分成输出、降维和门控三个互不重叠的区域。
		gate := z + uintptr(4*tokens*down.Rows)
		if fusedPanel != 0 {
			if err := p.projectInt8(projection, fusedPanel, p.projectionBuffer, z, tokens, down.Cols, down.Rows); err != nil {
				return err
			}
		} else if err := dense(down, normalized, z, tokens, 4*width, down.Rows); err != nil {
			return err
		}
		rows := uint32(down.Rows)
		// 先排所有位置的主向量，再排所有系数，Go 侧只需切片。
		inject := p.y + uintptr(4*tokens*width)
		if tiledMix {
			tmp := p.halfWorkspace
			cols, pitch, n := uint32(bottleneck), uint32(down.Rows), uint32(tokens)
			gy := uint32((tokens + 31) / 32)
			if p.activatePack != 0 {
				pack := [5]unsafe.Pointer{unsafe.Pointer(&z), unsafe.Pointer(&inject), unsafe.Pointer(&tmp), unsafe.Pointer(&rows), unsafe.Pointer(&n)}
				status := p.launch(p.activatePack, cols/32, gy*2, 1, 32, 1, 1, 0, p.stream, &pack[0], 0)
				runtime.KeepAlive(pack)
				if err := p.check("hc_activate_pack", status); err != nil {
					return err
				}
			} else {
				act := [3]unsafe.Pointer{unsafe.Pointer(&z), unsafe.Pointer(&inject), unsafe.Pointer(&rows)}
				status := p.launch(p.activateHC, bottleneck/32, uint32(tokens), 1, 32, 1, 1, 0, p.stream, &act[0], 0)
				runtime.KeepAlive(act)
				if err := p.check("hc_activate", status); err != nil {
					return err
				}
				pack := [5]unsafe.Pointer{unsafe.Pointer(&z), unsafe.Pointer(&tmp), unsafe.Pointer(&cols), unsafe.Pointer(&pitch), unsafe.Pointer(&n)}
				status = p.launch(p.packHalf, cols/32, gy*2, 1, 32, 1, 1, 0, p.stream, &pack[0], 0)
				runtime.KeepAlive(pack)
				if err := p.check("pack HC up input", status); err != nil {
					return err
				}
			}
			mixFn := p.wmmaHCMix
			gx, mixGy, mixThreads := uint32(width/16), gy, uint32(32)
			var fp16Out, bf16Out, w8a8Out uintptr
			if halfNorm {
				mixFn = p.hcHalf
				if p.hcWide != 0 && tokens >= 32 && tokens%32 == 0 {
					mixFn, gx, mixGy, mixThreads = p.hcWide, width/32, uint32((tokens+63)/64), 64
					if keep && !draft && normWeight == 0 && p.stream == 0 && !p.Graphs && !p.step.recording && !p.disableInputReuse {
						fp16Out = p.hcPackedFP16()
						if p.narrowProjections && router.Rows == 0 {
							bf16Out = p.hcPackedBF16()
						}
						if p.useWideInt8(tokens) && p.projectionBuffer != 0 {
							if router.Rows == 0 {
								w8a8Out = p.projectionBuffer
							} else if router.Rows == 256 {
								w8a8Out = p.projectionBuffer + maxTokens*8192*4
							}
						}
					}
				}
			}
			args := [8]unsafe.Pointer{
				unsafe.Pointer(&upPanel), unsafe.Pointer(&tmp), unsafe.Pointer(&normalized),
				unsafe.Pointer(&mixed), unsafe.Pointer(&n), unsafe.Pointer(&fp16Out), unsafe.Pointer(&bf16Out), unsafe.Pointer(&w8a8Out),
			}
			if normWeight != 0 {
				res := p.x + 2*workspace
				mixFn = p.hcFactors
				fp16Out, bf16Out, w8a8Out = 0, 0, 0
				args = [8]unsafe.Pointer{
					unsafe.Pointer(&upPanel), unsafe.Pointer(&tmp), unsafe.Pointer(&res),
					unsafe.Pointer(&normalized), unsafe.Pointer(&normWeight), unsafe.Pointer(&mixed), unsafe.Pointer(&n),
				}
			}
			status := p.launch(mixFn, gx, mixGy, 1, mixThreads, 1, 1, 0, p.stream, &args[0], 0)
			runtime.KeepAlive(args)
			if err := p.check("wmma_hc_mix", status); err != nil {
				return err
			}
			if fp16Out != 0 {
				p.hcReadyX, p.hcReadyN, p.hcHasBF16 = mixed, tokens, bf16Out != 0
			}
			if w8a8Out != 0 {
				p.hcW8A8X, p.hcW8A8N, p.hcW8A8Dst = mixed, tokens, w8a8Out
			}
		} else {
			act := [3]unsafe.Pointer{unsafe.Pointer(&z), unsafe.Pointer(&inject), unsafe.Pointer(&rows)}
			status := p.launch(p.activateHC, bottleneck/32, uint32(tokens), 1, 32, 1, 1, 0, p.stream, &act[0], 0)
			runtime.KeepAlive(act)
			if err := p.check("hc_activate", status); err != nil {
				return err
			}
			if err := dense(up, z, gate, tokens, down.Rows, 4*width); err != nil {
				return err
			}
			args := [3]unsafe.Pointer{unsafe.Pointer(&normalized), unsafe.Pointer(&gate), unsafe.Pointer(&mixed)}
			status = p.launch(p.mixHC, width/32, uint32(tokens), 1, 32, 1, 1, 0, p.stream, &args[0], 0)
			runtime.KeepAlive(args)
			if err := p.check("hc_mix", status); err != nil {
				return err
			}
		}
		// 路由分数复用已消费的降维区域。
		if keep && router.Rows == 256 {
			err := p.dense(router, mixed, gate, tokens, width, router.Rows)
			p.hcReadyX, p.hcReadyN, p.hcHasBF16 = 0, 0, false
			if err != nil {
				return err
			}
			return p.topExperts(gate, z, tokens)
		}
		if routeAddr != 0 {
			return p.dense(router, mixed, z, tokens, width, router.Rows)
		}
		return nil
	}); err != nil {
		return err
	}
	if state != nil {
		wideRoute := tokens > 8 && p.mixed && p.WMMA && p.HalfDown && p.DotExperts &&
			!p.Generic && !p.DisableDevicePairs && p.prefillRoutes != 0 && p.stream == 0 &&
			!p.step.recording && p.Projections == nil
		decodeRoute := tokens <= 8 && p.decodeRoutes != 0 && (p.stream == 0 || p.step.recording)
		state.DeviceRoute = state.DeviceRoute && keep && router.Rows == 256 && (wideRoute || decodeRoute) &&
			p.mapped.active && !p.Graphs && len(p.resident.whole) >= 40*3
		if state.DeviceRoute {
			p.mixedTokens, p.mixedRows = tokens, 256
			state.DeviceScale = true
			return nil
		}
		state.DeviceFinal = p.useWideInt8(tokens) && keep && router.Rows == 256 && len(state.Last) == tokens*8192 && p.mapped.active && !p.Graphs
		if len(state.Last) > 0 && !state.DeviceFinal {
			if err := p.readOutput(p.x+2*workspace+uintptr((tokens*8192-len(state.Last))*4), state.Last); err != nil {
				return err
			}
		}
		state.DeviceGates = keep && router.Rows == 64 && p.deltaGates != 0 && p.WMMA
	}
	if keep {
		asyncAttention := !p.DisableAsyncAttention && tokens > 8 && p.step.scaleFn != 0 &&
			p.mapped.pending && !p.Graphs && p.stream == 0 && p.deltaGates != 0
		if router.Rows == 0 && (p.step.recording || asyncAttention) {
			p.mixedTokens, p.mixedRows = tokens, 0
			state.DeviceScale = true
			return p.decodeKernel(p.step.scaleFn, uint32(tokens), p.y+uintptr(tokens*2048*4), p.deviceCoefficients())
		}
		if state.DeviceGates && !p.Graphs && p.mapped.active && (p.stream == 0 || p.step.recording) {
			p.mixedTokens, p.mixedRows = tokens, router.Rows
			state.DeviceScale = true
			return nil
		}
		end := len(out)
		if state.DeviceGates {
			end -= tokens * projected
		}
		if err := p.readOutput(p.y+uintptr(4*tokens*width), out[tokens*width:end]); err != nil {
			return err
		}
		p.mixedTokens, p.mixedRows = tokens, router.Rows
		return nil
	}
	if p.step.recording || deviceRows > 0 {
		return nil
	}
	return p.readOutput(p.y, out)
}

const historyBytes = 3 * 8192 * 4

// 卷积读取相邻块的原始输入，因此结果写在 y 后半区。前半区恰好容纳
// 每个位置 12288 个投影值和 4096 个 DeltaNet 输出。
func (p *Packed) convPrefill(qkv, conv, history, dst uintptr, reset, count uint32, fused bool) error {
	fn, groups := p.convHeads, (count+31)/32
	if fused {
		fn, groups = p.convBoundary, count/128
	}
	args := [6]unsafe.Pointer{unsafe.Pointer(&qkv), unsafe.Pointer(&conv), unsafe.Pointer(&history), unsafe.Pointer(&reset), unsafe.Pointer(&count), unsafe.Pointer(&dst)}
	status := p.launch(fn, 64, groups, 1, 32, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("conv_heads", status)
}

func (p *Packed) canPackHeads(out compute.PackedMatrix, tokens int) bool {
	if p.headW8A8 == 0 || !p.useWideInt8(tokens) || p.disableInputReuse || p.stream != 0 || p.projectionBuffer == 0 || out.Kind != 8 {
		return false
	}
	return p.tiles.weights[tileKey{p.cache[&out.Data[0]], 2048, 4096}] != 0
}

// 直接生成投影所需的 32 词元分块。尾块复制末行，和 pack_w8a8 一致。
func (p *Packed) packHeads(delta, gate, norm uintptr, count uint32) error {
	if p.hcW8A8Dst == p.projectionBuffer {
		p.hcW8A8X, p.hcW8A8N, p.hcW8A8Dst = 0, 0, 0
	}
	packed := p.projectionBuffer
	head := [5]unsafe.Pointer{unsafe.Pointer(&delta), unsafe.Pointer(&gate), unsafe.Pointer(&norm), unsafe.Pointer(&packed), unsafe.Pointer(&count)}
	status := p.launch(p.headW8A8, 32, (count+31)/32*32, 1, 32, 1, 1, 0, p.stream, &head[0], 0)
	runtime.KeepAlive(head)
	return p.check("head_w8a8", status)
}

func (p *Packed) normalizeHeads(x, gate, w uintptr, tokens uint32) error {
	args := [3]unsafe.Pointer{unsafe.Pointer(&x), unsafe.Pointer(&gate), unsafe.Pointer(&w)}
	status := p.launch(p.normalize, 32, tokens, 1, 32, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("normalize_head", status)
}

// Recurrent 保留门控向量直到最后一次归一化。卷积只覆盖投影结果的前 8192 项。
func (p *Packed) Recurrent(layer int, reset bool, w compute.RecurrentWeights, x, ab, out []float32) error {
	tokens := len(out) / 2048
	if p.mod == 0 || tokens < 1 || tokens > maxTokens || w.QKV.Cols != 2048 || w.Out.Cols != 4096 || layer < 0 || layer >= 30 || len(out) != tokens*2048 || len(ab) != tokens*64 || (x != nil && len(out) != len(x)) || len(w.Conv) != 4*8192*4 || len(w.Norm) != 128*4 {
		return errors.New("invalid recurrent arguments")
	}
	conv, norm := p.cache[&w.Conv[0]], p.cache[&w.Norm[0]]
	if conv == 0 || norm == 0 {
		return errors.New("missing recurrent weights")
	}
	params := p.x + uintptr(len(out)*4)
	if err := p.mixInput(x, tokens, 64); err != nil {
		return err
	}
	if w.Next != nil && w.Next.DeviceGates {
		var a, dt uintptr
		if len(w.ABytes) == 32*4 && len(w.DTBytes) == 32*4 {
			a, dt = p.cache[&w.ABytes[0]], p.cache[&w.DTBytes[0]]
		}
		if x != nil || p.deltaGates == 0 || ((a == 0 || dt == 0) && (len(w.A) != 32 || len(w.DT) != 32)) {
			return errors.New("invalid device gate weights")
		}
		// MixStreams 的输出按主向量、四个系数、原始门控投影排列。
		raw := p.y + uintptr(tokens*(2048+4)*4)
		// 放在主向量与持久残差之间的空闲尾部，避开队列中仍在使用的归一化输入。
		inject := p.y + uintptr(tokens*2048*4)
		coeff := p.deviceCoefficients()
		if a == 0 || dt == 0 {
			a = coeff - 64*4
			dt = a + 32*4
			if err := p.writeInput(a, w.A); err != nil {
				return err
			}
			if err := p.writeInput(dt, w.DT); err != nil {
				return err
			}
		}
		args := [6]unsafe.Pointer{unsafe.Pointer(&raw), unsafe.Pointer(&a), unsafe.Pointer(&dt), unsafe.Pointer(&params), unsafe.Pointer(&inject), unsafe.Pointer(&coeff)}
		status := p.launch(p.deltaGates, uint32(tokens), 1, 1, 32, 1, 1, 0, p.stream, &args[0], 0)
		runtime.KeepAlive(args)
		if err := p.check("delta_gates", status); err != nil {
			return err
		}
		w.Next.DeviceGates = false
	} else if err := p.writeInput(params, ab); err != nil {
		return err
	}
	if len(w.QKV.Data) == 0 || len(w.Out.Data) == 0 {
		return errors.New("empty recurrent weight")
	}
	if err := p.replay(graphKey{serial: p.SerialState, tokens: tokens, first: p.cache[&w.QKV.Data[0]], second: p.cache[&w.Out.Data[0]], conv: conv, norm: norm, layer: layer, reset: reset}, func() error {
		panel := p.tiles.weights[tileKey{p.cache[&w.QKV.Data[0]], 12288, 2048}]
		fused := p.convQKV != 0 && p.convHeads != 0 && tokens >= 512 && tokens%128 == 0 && p.wideQKV != 0 && p.WMMA && !p.SerialState && p.stream == 0 && len(p.active) == 0 && p.verifyRows == 0 && w.QKV.Kind == 8 && panel != 0
		if fused {
			if err := p.projectConv(panel, conv, uint32(tokens)); err != nil {
				return err
			}
		} else if err := p.dense(w.QKV, p.x, p.y, tokens, 2048, 12288); err != nil {
			return err
		}
		original := p.state
		if len(p.active) > 0 {
			defer func() { p.state = original }()
		}
		deltaBatch := p.y + uintptr(12288*4*tokens)
		// 同一层的位置按顺序读写历史。两端的投影可并行处理整批。
		outDst := p.y
		if w.Next != nil && p.mapped.active && !p.step.recording && tokens >= 96 {
			outDst = p.savedDelta()
		}
		step := tokens
		if p.SerialState || len(p.active) > 1 {
			step = 1
		}
		count := uint32(step)

		for t := 0; t < tokens; t += step {
			qkv := p.y + uintptr(t*12288*4)
			first := reset && t == 0
			if len(p.active) > 0 {
				p.state = p.active[min(t, len(p.active)-1)].state
			}
			history := p.state + 30*stateBytes + uintptr(layer)*historyBytes
			var clearState uint32
			if first {
				clearState = 1
			}
			input := qkv
			if p.convHeads != 0 && count >= 96 {
				input = p.y + 2*workspace
				if err := p.convPrefill(qkv, conv, history, input, clearState, count, fused); err != nil {
					return err
				}
			} else {
				backup := p.snapshotRows(count, 30*stateBytes+uintptr(layer)*historyBytes)
				args := [5 + 7]unsafe.Pointer{unsafe.Pointer(&qkv), unsafe.Pointer(&conv), unsafe.Pointer(&history), unsafe.Pointer(&clearState), unsafe.Pointer(&count)}
				for i := range backup {
					args[len(args)-len(backup)+i] = unsafe.Pointer(&backup[i])
				}
				status := p.launch(p.conv, 8192/128, 1, 1, 32, 1, 1, 0, p.stream, &args[0], 0)
				runtime.KeepAlive(args)
				if err := p.check("causal_conv", status); err != nil {
					return err
				}
			}
			deltaOut := deltaBatch + uintptr(t*4096*4)
			if err := p.runDelta(layer, first, input, deltaOut, params+uintptr(t*64*4), count); err != nil {
				return err
			}
			gate := qkv + 8192*4
			if count >= 512 && count%128 == 0 && p.headHalf != 0 && !p.disableInputReuse && p.useHalfOut(2048, 4096, tokens) && w.Out.Kind == 8 && p.tiles.weights[tileKey{p.cache[&w.Out.Data[0]], 2048, 4096}] != 0 {
				packed := p.halfWorkspace
				head := [5]unsafe.Pointer{unsafe.Pointer(&deltaOut), unsafe.Pointer(&gate), unsafe.Pointer(&norm), unsafe.Pointer(&packed), unsafe.Pointer(&count)}
				status := p.launch(p.headHalf, 32, (count+15)/16*16, 1, 32, 1, 1, 0, p.stream, &head[0], 0)
				runtime.KeepAlive(head)
				if err := p.check("head_half", status); err != nil {
					return err
				}
				packing := packedFP16
				return p.denseWith(w.Out, deltaOut, outDst, tokens, 4096, 2048, &packing)
			}
			if count >= 96 && p.canPackHeads(w.Out, tokens) {
				if err := p.packHeads(deltaOut, gate, norm, count); err != nil {
					return err
				}
				packing := packedW8A8
				return p.denseWith(w.Out, deltaOut, outDst, tokens, 4096, 2048, &packing)
			}
			if err := p.normalizeHeads(deltaOut, gate, norm, count); err != nil {
				return err
			}
		}
		if err := p.dense(w.Out, deltaBatch, outDst, tokens, 4096, 2048); err != nil {
			return err
		}
		return nil
	}); err != nil {
		return err
	}
	if w.Next != nil {
		w.Next.Source = compute.RecurrentDelta
		if p.mapped.active && !p.step.recording && tokens >= 96 {
			w.Next.Source = compute.SavedDelta
		}
		return p.deferDelta()
	}
	return p.readOutput(p.y, out)
}

// Greedy 输出投影独占专家临时区，248320 个分数都留在设备上。
func (p *Packed) Greedy(w compute.PackedMatrix, x []float32) (int, error) {
	if p.mod == 0 || w.Rows != maxFloats || len(x) != w.Cols || len(x) < 1 || len(x) > 8192 {
		return 0, errors.New("invalid output projection")
	}
	if err := p.writeInput(p.x, x); err != nil {
		return 0, err
	}
	if w.Cols == 2560 && w.Kind == 8 && p.useFlashDecodeQ8(1) {
		if err := p.quantizeFlashQ8(p.x, p.flashDecMixedQ8(), len(x)); err != nil {
			return 0, err
		}
		if err := p.flashQ8DensePreQ(w, p.flashDecMixedQ8(), p.scratch, 1); err != nil {
			return 0, err
		}
		return p.selectToken()
	}
	if err := p.project(w, nil, p.x, p.scratch, len(x), maxFloats); err != nil {
		return 0, err
	}
	return p.selectToken()
}

func (p *Packed) selectToken() (int, error) { return p.selectRows(maxFloats, nil) }

// DraftToken 计算草稿词表内的最大概率。主干仍用完整词表确认结果。
func (p *Packed) DraftToken(w compute.PackedMatrix, x []float32, anchor int, recent []int) (int, float32, error) {
	if w.Rows != maxFloats || len(x) != w.Cols || (w.Cols != 2048 && !(w.Cols == 2560 && w.Kind == 8)) || p.mod == 0 {
		return 0, 0, errors.New("invalid draft projection")
	}
	if err := p.writeInput(p.x, x); err != nil {
		return 0, 0, err
	}
	if w.Cols == 2560 {
		// Flash-Next shares the Q8 head. Outside the frequent prefix,
		// keep the full vocabulary so rare scripts can continue a run.
		const frequent = 131072
		if anchor >= 0 && anchor < frequent && !p.SplitDraft {
			w.Rows = frequent
		}
		if p.useFlashDecodeQ8(1) {
			if err := p.quantizeFlashQ8(p.x, p.flashDecMixedQ8(), len(x)); err != nil {
				return 0, 0, err
			}
			if anchor >= 0 && anchor < flashSketchRows && !p.SplitDraft && p.flashSketch.ready {
				rows := uint32(flashSketchRows)
				if anchor < flashSketchFastRows {
					rows = flashSketchFastRows
				}
				if err := p.flashSketchProject(p.flashDecMixedQ8(), p.scratch, rows); err != nil {
					return 0, 0, err
				}
				var prob float32
				id, err := p.selectRows(rows, &prob)
				return id, prob, err
			}
			if err := p.flashQ8DensePreQ(w, p.flashDecMixedQ8(), p.scratch, 1); err != nil {
				return 0, 0, err
			}
		} else if err := p.project(w, nil, p.x, p.scratch, len(x), w.Rows); err != nil {
			return 0, 0, err
		}
		var prob float32
		id, err := p.selectRows(uint32(w.Rows), &prob)
		return id, prob, err
	}
	prefix := 32768
	if !p.SplitDraft {
		prefix = max(prefix, p.draftQ4.Rows)
	}
	var extra []float32
	subset := anchor < prefix
	if !p.SplitDraft && w.Kind == 14 && len(w.Data) == maxFloats*1680 {
		extra, subset = p.draftSubset(anchor, recent)
	}
	table := p.x + 8192*4
	if len(extra) > 0 {
		if err := p.writeInput(table, extra); err != nil {
			return 0, 0, err
		}
	}
	// 补充词从原始 Q6_K 权重读取，主干始终使用完整词表。
	full := w
	if subset {
		w.Rows = prefix
		if p.draftQ4.Rows != 0 && !p.SplitDraft {
			w = p.draftQ4
		}
	}
	if err := p.project(w, nil, p.x, p.scratch, len(x), w.Rows); err != nil {
		return 0, 0, err
	}
	if len(extra) > 0 {
		if err := p.decodeKernel(p.draftExtra, uint32(len(extra)), p.cache[&full.Data[0]], p.x, table, p.scratch+uintptr(prefix*4)); err != nil {
			return 0, 0, err
		}
	}
	var prob float32
	id, err := p.selectRows(uint32(w.Rows+len(extra)), &prob)
	if err == nil && id >= w.Rows {
		id = int(extra[id-w.Rows])
	}
	return id, prob, err
}

// 第一遍固定 512 个 wave，调用者至少提供 16384 个词。
func (p *Packed) selectRows(rows uint32, confidence *float32) (int, error) {
	const parts = 512
	result := p.y + 4*parts
	if p.step.recording {
		result = p.step.control + 16
	}
	if err := p.argmaxBatch(rows, 1, result); err != nil {
		return 0, err
	}
	if p.step.recording {
		return 0, nil
	}
	// readOutput 只复制字节。按 int32 解释这四个字节，负数编码非法分数的位置。
	var out [2]float32
	n := 1
	if confidence != nil {
		if err := p.decodeKernel(p.draftMass, parts, p.scratch, result, p.y, uintptr(rows)); err != nil {
			return 0, err
		}
		if err := p.decodeKernel(p.draftProbability, 1, p.y, result); err != nil {
			return 0, err
		}
		n = 2
	}
	if err := p.readOutput(result, out[:n]); err != nil {
		return 0, err
	}
	if confidence != nil {
		*confidence = out[1]
	}
	id := *(*int32)(unsafe.Pointer(&out[0]))
	if id < 0 {
		return 0, fmt.Errorf("invalid logit %d", ^id)
	}
	if uint32(id) >= rows {
		return 0, fmt.Errorf("invalid token ID %d", id)
	}
	return int(id), nil
}

func (p *Packed) topExperts(scores, out uintptr, tokens int) error {
	args := [2]unsafe.Pointer{unsafe.Pointer(&scores), unsafe.Pointer(&out)}
	status := p.launch(p.routeTop8, uint32(tokens), 1, 1, 32, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("route_top8", status)
}

const checkpointBytes = 30 * (stateBytes + historyBytes)

func (p *Packed) snapshotRows(rows uint32, offset uintptr) (dst [7]uintptr) {
	if rows == p.verifyRows && rows > 1 && rows <= 8 {
		for i := range rows - 1 {
			dst[i] = p.snapshots[i] + offset
		}
	}
	return dst
}

// BeginVerify 为最多七个候选各保留一份可恢复的主干状态。最后一行直接留在工作区。
func (p *Packed) BeginVerify(rows int) error {
	if p.verifyRows != 0 || p.Graphs || p.SerialState || rows < 2 || rows > 8 {
		return errors.New("invalid MTP verification batch")
	}
	if p.checkpoint == 0 {
		if err := p.check("allocate checkpoints", p.malloc(&p.checkpoint, 3*checkpointBytes)); err != nil {
			return err
		}
		for i := range 3 {
			p.snapshots[i] = p.checkpoint + uintptr(i)*checkpointBytes
		}
	}
	// 第四到第七个候选按需分配，原有短批不增加常驻内存。
	if rows > 4 && p.extraCheckpoint == 0 {
		if err := p.check("allocate wide checkpoints", p.malloc(&p.extraCheckpoint, 4*checkpointBytes)); err != nil {
			return err
		}
		for i := range 4 {
			p.snapshots[3+i] = p.extraCheckpoint + uintptr(i)*checkpointBytes
		}
	}
	p.verifyRows = uint32(rows)
	return nil
}

func (p *Packed) CanVerifyCopy() bool {
	return p.mixed && p.WMMA && p.HalfDown && p.DotExperts &&
		p.mapped.active && !p.Graphs && !p.SerialState && p.stream == 0 && !p.step.recording &&
		!p.Generic && !p.SplitDecodeExperts && !p.DisableDevicePairs && p.Probe == 0 &&
		p.Projections == nil && p.prefillRoutes != 0 && p.decodeRoutes != 0 &&
		len(p.active) == 0 && len(p.resident.whole) >= 40*3
}

// BeginCopy 为历史复制保留一个起点，避免每个位置都复制整份循环状态。
// 全部命中直接提交，出现拒绝时由模型层从起点重放已接受的部分。
func (p *Packed) BeginCopy(rows int) error {
	if rows <= 8 || rows > compute.MaxCopyRows || !p.CanVerifyCopy() {
		return errors.New("invalid wide copy")
	}
	if err := p.BeginVerify(2); err != nil {
		return err
	}
	if err := p.check("save copy origin", p.copyGPU(p.snapshots[0], p.state, checkpointBytes)); err != nil {
		p.verifyRows = 0
		return err
	}
	p.verifyRows = uint32(rows)
	return nil
}

func (p *Packed) EndCopy(commit bool) error {
	if p.verifyRows <= 8 {
		return errors.New("no wide copy pending")
	}
	p.verifyRows = 0
	if !commit {
		p.state, p.snapshots[0] = p.snapshots[0], p.state
	}
	return nil
}

// EndVerify 只恢复第一处不匹配之前的状态，追加式 KV 用位置截断。
func (p *Packed) EndVerify(keep int) error {
	rows := int(p.verifyRows)
	p.verifyRows = 0
	if keep < 1 || keep > rows || rows > 8 {
		return errors.New("invalid MTP prefix")
	}
	if keep == rows {
		return nil
	}
	// 交换地址即可提交正确前缀。原状态成为空闲快照，下一轮可以直接覆盖。
	p.state, p.snapshots[keep-1] = p.snapshots[keep-1], p.state
	return nil
}

// routeTables 只用于已完整预载的单步解码或多位置验证。三张表在同一条
// GPU 队列中依次生成、消费，下一层写回前无需主机读取路由结果。
func (p *Packed) routeTables(w compute.ExpertFFN, tokens int, weights uintptr) error {
	if p.mixedTokens != tokens || p.mixedRows != 256 || tokens > 8 && uint32(tokens) != p.verifyRows || p.decodeRoutes == 0 {
		return errors.New("missing device routes")
	}
	p.mixedTokens, p.mixedRows = 0, 0
	var addr, size [3]uintptr
	for i, m := range []compute.PackedMatrix{w.Gate, w.Up, w.Down} {
		block, ok := p.resident.whole[&m.Data[0]]
		if !ok || block.end-block.next != uintptr(len(m.Data)) {
			return errors.New("missing expert block")
		}
		addr[i], size[i] = block.next, uintptr(len(m.Data)/256)
	}
	inject := p.y + uintptr(tokens*2048*4)
	scale := p.deviceCoefficients()
	n := uint32(tokens)
	args := [11]unsafe.Pointer{unsafe.Pointer(&inject), unsafe.Pointer(&weights), unsafe.Pointer(&scale), unsafe.Pointer(&p.table), unsafe.Pointer(&addr[0]), unsafe.Pointer(&addr[1]), unsafe.Pointer(&addr[2]), unsafe.Pointer(&size[0]), unsafe.Pointer(&size[1]), unsafe.Pointer(&size[2]), unsafe.Pointer(&n)}
	fn := p.decodeRoutes
	if tokens > 1 && p.pairedRoutes != 0 && !p.DisableReuse {
		fn = p.pairedRoutes
	}
	status := p.launch(fn, n, 1, 1, 32, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	p.Requests += uint64(24 * tokens)
	p.Hits += uint64(24 * tokens)
	return p.check("decode routes", status)
}

func (p *Packed) argmaxBatch(rows, batch uint32, result uintptr) error {
	for pass, groups := range []uint32{512, 1} {
		finish := uint32(pass)
		args := [5]unsafe.Pointer{unsafe.Pointer(&p.scratch), unsafe.Pointer(&p.y), unsafe.Pointer(&result), unsafe.Pointer(&finish), unsafe.Pointer(&rows)}
		status := p.launch(p.argmax, groups, batch, 1, 32, 1, 1, 0, p.stream, &args[0], 0)
		runtime.KeepAlive(args)
		if err := p.check("argmax", status); err != nil {
			return err
		}
	}
	return nil
}

// GreedyBatch 对所有验证行共用一次词表读取，最后只取回每行胜出的 ID。
func (p *Packed) GreedyBatch(w compute.PackedMatrix, x []float32) ([]int, error) {
	width := w.Cols
	if width != 2048 && !(width == 2560 && w.Kind == 8 && len(x) <= compute.FlashNextVerifyRows*width) {
		return nil, errors.New("invalid verification head width")
	}
	n := len(x) / width
	if p.mod == 0 || n < 2 || n > 8 && uint32(n) != p.verifyRows || len(x) != n*width || w.Rows != maxFloats || p.step.recording {
		return nil, errors.New("invalid verification head")
	}
	if err := p.writeInput(p.x, x); err != nil {
		return nil, err
	}
	if width == 2560 && w.Kind == 8 && p.useFlashDecodeQ8(n) {
		if err := p.quantizeFlashQ8(p.x, p.flashDecMixedQ8(), n*width); err != nil {
			return nil, err
		}
		if err := p.flashQ8DensePreQ(w, p.flashDecMixedQ8(), p.scratch, n); err != nil {
			return nil, err
		}
	} else if err := p.dense(w, p.x, p.scratch, n, width, maxFloats); err != nil {
		return nil, err
	}
	result := p.y + uintptr(n*512*4)
	if err := p.argmaxBatch(maxFloats, uint32(n), result); err != nil {
		return nil, err
	}
	var ids [compute.MaxCopyRows]int32
	if err := p.readOutput(result, unsafe.Slice((*float32)(unsafe.Pointer(&ids[0])), n)); err != nil {
		return nil, err
	}
	out := make([]int, n)
	for i, id := range ids[:n] {
		if id < 0 || id >= maxFloats {
			return nil, fmt.Errorf("invalid verification result %d at row %d", id, i)
		}
		out[i] = int(id)
	}
	return out, nil
}

func (p *Packed) launchPairMix(mix uintptr, groups uint32, tokens int, parts, coeff, shared, scalar uintptr) error {
	args := [4]unsafe.Pointer{unsafe.Pointer(&parts), unsafe.Pointer(&coeff), unsafe.Pointer(&shared), unsafe.Pointer(&scalar)}
	status := p.launch(mix, groups, uint32(tokens), 1, 32, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("mix_experts", status)
}

func (p *Packed) hcPackedFP16() uintptr { return p.halfWorkspace + workspace + (16 << 20) }
func (p *Packed) hcPackedBF16() uintptr { return p.halfWorkspace + workspace + (32 << 20) }

func (p *Packed) hasHCPackedFP16(x uintptr, n, pitch int) bool {
	return p.hcReadyN == n && p.hcReadyX == x && pitch == 2048 && p.stream == 0
}

func (p *Packed) hasHCPackedBF16(x uintptr, n, pitch int) bool {
	return p.hcHasBF16 && p.hasHCPackedFP16(x, n, pitch)
}

// 每组处理 128 个位置。前 3 行单独连接上一组的卷积历史。
func (p *Packed) projectConv(panel, conv uintptr, n uint32) error {
	cols, stride, rows := uint32(2048), uint32(2048/32*34), uint32(12288)
	tmp, x, y, dst := p.halfWorkspace, p.x, p.y, p.y+2*workspace
	if !p.disableInputReuse && p.hasHCPackedFP16(x, int(n), 2048) {
		tmp = p.hcPackedFP16()
		p.hcReadyX, p.hcReadyN, p.hcHasBF16 = 0, 0, false
	} else {
		args := [10]unsafe.Pointer{unsafe.Pointer(&x), unsafe.Pointer(&tmp), unsafe.Pointer(&cols), unsafe.Pointer(&cols), unsafe.Pointer(&n)}
		rc := p.launch(p.packHalf, 64, n/16, 1, 32, 1, 1, 0, p.stream, &args[0], 0)
		runtime.KeepAlive(args)
		if err := p.check("pack conv", rc); err != nil {
			return err
		}
	}
	args := [10]unsafe.Pointer{unsafe.Pointer(&panel), unsafe.Pointer(&tmp), unsafe.Pointer(&y), unsafe.Pointer(&cols), unsafe.Pointer(&stride), unsafe.Pointer(&rows), unsafe.Pointer(&cols), unsafe.Pointer(&n), unsafe.Pointer(&conv), unsafe.Pointer(&dst)}
	rc := p.launch(p.convQKV, 2, n/128, 24, 256, 1, 1, 0, p.stream, &args[0], 0)
	runtime.KeepAlive(args)
	return p.check("QKV conv", rc)
}
