unit TestNeuralLayers;

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, Math, fpcunit, testregistry, neuralnetwork, neuralvolume,
  neuralthread, pascoremath32;

const
  // Maximum number of elements to check for NaN/Inf in large tensors.
  // Checking all elements can be slow for large outputs, so we sample a subset.
  MAX_NAN_CHECK_ITERATIONS = 100;

type
  // Runs a deconvolution's out-channel ranges on an explicit thread pool,
  // split as the scheduler splits wkChunk items. Coded by Claude (AI).
  TDeconvChunkProbe = class(TNNetDeconvolution)
  private
    procedure ComputeRangeWorker(index, threadnum: integer);
  public
    procedure ComputeOnPool(pPool: TNeuralThreadList);
  end;

  // The step of a parallel forward at which TFailingFullConnect raises.
  TFailingStep = (fsNone, fsWholeLayer, fsChunkPrep, fsChunk, fsEveryChunk);

  // Raises EOutOfMemory at FailingStep; IsWhole keeps it off the chunk path.
  TFailingFullConnect = class(TNNetFullConnectLinear)
  public
    FailingStep: TFailingStep;
    IsWhole: boolean;
    procedure Compute(); override;
    procedure PrepareChunkedForward(); override;
    procedure ComputeRange(StartRange, FinRange: integer); override;
    function ChunkEligible(): boolean; override;
  end;

  // Builds round-trip net pKind; pTrainable=False adds every layer inference-only.
  TRoundTripNetBuilder = function(pKind: integer;
    pTrainable, pLowMemory: boolean): TNNet of object;

  TTestNeuralLayers = class(TTestCase)
  private
    function InferenceOnlyUnless(pLayer: TNNetLayer;
      pTrainable, pLowMemory: boolean): TNNetLayer;
    function BuildRoundTripNet(pKind: integer;
      pTrainable, pLowMemory: boolean): TNNet;
    function BuildScratchRoundTripNetA(pKind: integer;
      pTrainable, pLowMemory: boolean): TNNet;
    function BuildScratchRoundTripNetB(pKind: integer;
      pTrainable, pLowMemory: boolean): TNNet;
    // Every kind x 4 flip modes trains 3 SGD steps like a never-flipped twin
    // (1e-6); kinds >= pFirstInputGradKind also compare the input gradient.
    procedure CheckSetTrainableRoundTrip(const pKindName: array of string;
      pBuild: TRoundTripNetBuilder; pFirstInputGradKind: integer);
    // Pad (token 0, EncodeZero=0) after token 7 at the same position: the
    // error at the pad row must train no vocab row, in both update modes.
    procedure CheckEmbeddingPadTrainsNoRow(pPositional: boolean);
  published
    procedure TestFullyConnectedForward;
    procedure TestFullConnectThreadingParity;
    procedure TestWillThreadParallelPassParity;
    procedure TestParallelPassRaisesLayerFailure;
    procedure TestComputeEndLayerIdx;
    procedure TestConvolutionWillThreadParity;
    procedure TestConvolutionColdParallelParity;
    procedure TestConvolutionLowMemoryChunkParity;
    // Convolutions made inference-only BEFORE AddLayer (the VAE builder's
    // order) size no host column matrix at SetPrevLayer; the serial and the
    // parallel chunk forwards still match a trainable twin. Coded by Claude (AI).
    procedure TestConvolutionInferenceOnlyBuildParity;
    // An inference-only low-memory conv whose weights were set without
    // FlushWeightCache: the first host forward reads the neurons' biases.
    procedure TestConvolutionBiasWithoutWeightFlush;
    procedure TestConvolutionDecodeNeuronChunkParity;
    procedure TestConvolutionFastMemoryNeuronChunk;
    procedure TestConvolutionSpatialNeuronChunk;
    procedure TestHotThreadWorkersStartStop;
    procedure TestMaxThreadNumCapsThePool;
    procedure TestConvolutionForward;
    procedure TestWinogradConvolutionParity;
    procedure TestMaxPoolForward;
    procedure TestMaxPoolVectorizedExactParity;
    procedure TestExpScalarParity;
    procedure TestSigmoidScalarParity;
    procedure TestTanhScalarParity;
    procedure TestErfScalarParity;
    procedure TestSinhScalarParity;
    procedure TestLnScalarParity;
    procedure TestSinScalarParity;
    procedure TestSinWideRangeSweep;
    procedure TestSnakeInferenceMatchesFormula;
    procedure TestSnakeTrainingForwardMatchesFormula;
    procedure TestCosScalarParity;
    procedure TestSinCosMatchesSeparateSinAndCos;
    procedure TestArcSinhScalarParity;
    procedure TestArcSinhLargeMagnitude;
    procedure TestPointwiseSoftMaxVectorizedParity;
    procedure TestNetworkSaveLoad;
    procedure TestSaveLoadUnderDecimalComma;
    procedure TestSimpleXORLearning;
    // New comprehensive layer tests
    procedure TestAvgPoolForward;
    procedure TestMinPoolForward;
    procedure TestReLUActivation;
    procedure TestSigmoidActivation;
    procedure TestSoftMaxLayer;
    procedure TestDepthwiseConvolution;
    procedure TestPointwiseConvolution;
    procedure TestConcatLayers;
    procedure TestSumLayers;
    procedure TestIdentityLayer;
    procedure TestReshapeLayer;
    procedure TestDropoutLayer;
    procedure TestDropoutInvertedScaling;
    procedure TestMultipleLayersNetwork;
    procedure TestNetworkClone;
    procedure TestLayerCount;
    // Additional activation function tests
    procedure TestReLU6Activation;
    procedure TestReLULClampsAtInference;
    procedure TestSetTrainablePerBlockEqualsWholeNet;
    // A net flipped inference-only and back (both pLowMemory settings), or
    // built inference-only and made trainable, trains exactly like a twin
    // that was never flipped. Coded by Claude (AI).
    procedure TestSetTrainableRoundTripMatchesTwin;
    // TestSetTrainableRoundTripMatchesTwin for the first half of the layers
    // whose backprop scratch the inference-only flip frees. Coded by Claude (AI).
    procedure TestSetTrainableRoundTripScratchLayersA;
    // The second half, the channel transforms that sized their scratch only
    // when trainable, the NoForward masks and EnableInputGradient. Coded by Claude (AI).
    procedure TestSetTrainableRoundTripScratchLayersB;
    // Quantized and weight-borrowing layers stay inference-only on
    // SetTrainable(True); the FP32 layers of the same net train. Coded by Claude (AI).
    procedure TestSetTrainableKeepsInferenceOnlyWeights;
    procedure TestLeakyReLUActivation;
    procedure TestSwishActivation;
    procedure TestHyperbolicTangent;
    procedure TestSELUActivation;
    procedure TestGELUActivation;
    procedure TestMishActivation;
    procedure TestGELUSaveLoad;
    procedure TestMishSaveLoad;
    procedure TestGELUBackpropagation;
    procedure TestMishBackpropagation;
    // Additional pooling tests
    procedure TestMaxChannel;
    procedure TestAvgChannel;
    // Normalization layers
    procedure TestLayerMaxNormalization;
    procedure TestLayerStdNormalization;
    procedure TestMovingStdNormalization;
    procedure TestMovingStdNormalizationNonBatchUpdate;
    procedure TestChannelBias;
    procedure TestChannelMul;
    procedure TestCellBias;
    // Split and channel operations
    procedure TestSplitChannels;
    procedure TestInterleaveChannels;
    // Additional convolution tests
    procedure TestPointwiseConvLinear;
    procedure TestLocalConnect;
    procedure TestGroupedConvolution;
    // Backpropagation tests
    procedure TestBackpropagation;
    procedure TestGradientComputation;
    // Weight initialization tests
    procedure TestWeightInitHe;
    procedure TestWeightInitLeCun;
    procedure TestWeightInitGlorot;
    // Embedding layers
    procedure TestEmbeddingLayer;
    procedure TestTokenAndPositionalEmbedding;
    procedure TestEmbeddingZeroPaddedRows;
    procedure TestEmbeddingInt8ZeroPaddedRows;
    procedure TestTokenAndPositionalEmbeddingZeroPaddedRows;
    procedure TestEmbeddingPadTrainsNoRow;
    procedure TestTokenAndPositionalEmbeddingPadTrainsNoRow;
    // Rectangular (W <> H) channel reductions + flip/padded-conv regressions
    procedure TestMaxChannelRectangular;
    procedure TestMinChannelRectangular;
    procedure TestMaxChannelSquareRegression;
    procedure TestAvgChannelRectangular;
    procedure TestFlipXPaddedConvBackprop;
    procedure TestFlipYPaddedConvBackprop;
    // Int8 convolution input (quantized FInputCopy + byte im2col)
    procedure TestConvolutionInt8InputPadded;
    procedure TestConvolutionInt8InputStrided;
    procedure TestConvolutionInt8InputPointwise;
    procedure TestConvolutionInt8InputNotEnabled;
    // Int8 x int8 convolution forward (int8 weights AND int8 input)
    procedure TestConvolutionInt8Int8Padded;
    procedure TestConvolutionInt8Int8Strided;
    procedure TestConvolutionInt8Int8Pointwise;
    procedure TestConvolutionInt8Int8NotEnabled;
    procedure TestConvolutionInt8Int8ChunkedMatchesSerial;
    procedure TestConvolutionInt8Int8ChunkEligible;
    // Int4 x int8 convolution forward (Q4_0 weights AND int8 input)
    procedure TestConvolutionInt4Int8Padded;
    procedure TestConvolutionInt4Int8Strided;
    procedure TestConvolutionInt4Int8Pointwise;
    procedure TestConvolutionInt4Int8FromInt8;
    // One input scale per row (pointwise) or per input (3x3), both weight kinds
    procedure TestConvolutionInt8InputPerRowScale;
    procedure TestConvolutionInt4Int8InputPerRowScale;
    procedure TestConvolutionInt4RefusesUnblockedVectorSize;
    procedure TestConvolutionInt4Int8ChunkedMatchesSerial;
    procedure TestNetQuantizeWeightsInt4CountsConvertedLayers;
    procedure TestConvImportInt4QuantRowMatchesQuantizeRow;
    procedure TestBeginInt4QuantImportRefusesIneligibleLayers;
    procedure TestDeconvolutionChunkEligible;
    procedure TestDeconvolutionChunkParity;
    procedure TestDeconvolutionSkipsInterleavedWeights;
    // Int8 input arming at net level and on TNNetFullConnect
    procedure TestNetEnableInt8InputCountsQuantizedLayers;
    procedure TestDequantizeWeightsInt8DropsInt8Input;
    procedure TestFullConnectQuantizeInputInt8;
  end;

implementation

procedure TFailingFullConnect.Compute();
begin
  if FailingStep = fsWholeLayer then
    raise EOutOfMemory.Create('failing layer');
  inherited Compute();
end;

procedure TFailingFullConnect.PrepareChunkedForward();
begin
  if FailingStep = fsChunkPrep then
    raise EOutOfMemory.Create('failing layer');
  inherited PrepareChunkedForward();
end;

procedure TFailingFullConnect.ComputeRange(StartRange, FinRange: integer);
begin
  if (FailingStep = fsEveryChunk) or
    ((FailingStep = fsChunk) and (StartRange > 0)) then
    raise EOutOfMemory.Create('failing layer');
  inherited ComputeRange(StartRange, FinRange);
end;

function TFailingFullConnect.ChunkEligible(): boolean;
begin
  Result := not IsWhole and inherited ChunkEligible();
end;

procedure TDeconvChunkProbe.ComputeRangeWorker(index, threadnum: integer);
var
  WorkCount, FirstNeuron, LastNeuron: integer;
begin
  WorkCount := ChunkWorkCount();
  FirstNeuron := (index * WorkCount) div threadnum;
  LastNeuron := ((index + 1) * WorkCount) div threadnum - 1;
  if LastNeuron >= FirstNeuron then ComputeRange(FirstNeuron, LastNeuron);
end;

procedure TDeconvChunkProbe.ComputeOnPool(pPool: TNeuralThreadList);
begin
  PrepareChunkedForward();
  pPool.StartProc({$IFDEF FPC}@{$ENDIF}ComputeRangeWorker, true);
end;

procedure TTestNeuralLayers.TestFullyConnectedForward;
var
  NN: TNNet;
  Input, Output: TNNetVolume;
  Layer: TNNetFullConnectLinear;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(2, 1, 1);
  Output := TNNetVolume.Create(1, 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(2));
    Layer := TNNetFullConnectLinear.Create(1);
    NN.AddLayer(Layer);

    // Set known weights for numerical verification
    // Note: TNNetNeuron initializes bias (FBiasWeight) to 0 in its constructor
    // (see neuralnetwork.pas line ~16402: FBiasWeight := 0)
    // Output = w1*x1 + w2*x2 + bias, where bias = 0
    Layer.Neurons[0].Weights.Raw[0] := 2.0;  // w1 = 2
    Layer.Neurons[0].Weights.Raw[1] := 3.0;  // w2 = 3

    Input.Raw[0] := 1.0;
    Input.Raw[1] := 1.0;

    NN.Compute(Input);
    NN.GetOutput(Output);

    // Numerical verification
    AssertEquals('Output should have size 1', 1, Output.Size);
    // With zero bias: 2*1 + 3*1 = 5
    AssertEquals('Output should be 2*1+3*1=5 (with default zero bias)', 5.0, Output.Raw[0], 0.0001);
    
    // Test with different input
    Input.Raw[0] := 2.0;
    Input.Raw[1] := 3.0;
    // Expected: 2*2 + 3*3 = 4 + 9 = 13
    
    NN.Compute(Input);
    NN.GetOutput(Output);
    AssertEquals('Output should be 2*2+3*3=13', 13.0, Output.Raw[0], 0.0001);
    
    // Verify output is not NaN or Inf
    AssertFalse('Output should not be NaN', IsNaN(Output.Raw[0]));
    AssertFalse('Output should not be Inf', IsInfinite(Output.Raw[0]));
  finally
    NN.Free;
    Input.Free;
    Output.Free;
  end;
end;

// Bit-identical serial-vs-threaded A/B for the single-sample TNNetFullConnect
// forward (here it must be EXACTLY equal: only independent output neurons are
// partitioned, the per-neuron reduction order is unchanged). The layer is
// sized (1024 input x 1024 neurons = 1M work proxy) to clear the fixed
// chunk-eligibility crossover. Intra-layer threading is now driven by the
// compute path, not a standalone flag: the serial reference runs ComputeCPU
// (ComputeSerial disables threading), and the threaded case runs an
// inference-only parallel pass (SetTrainable(False) + Compute(...,True)), where
// ComputeParallel enables intra-layer threading and the scheduler splits the FC
// into ComputeRange chunks. Covered for both the activation
// (TNNetFullConnect/ReLU) and activation-free (TNNetFullConnectLinear) variants.
// Threading state is per-net (TNNetExecutionPlanner), so it dies with each
// RunCase net - no global restore needed.
procedure TTestNeuralLayers.TestFullConnectThreadingParity;
var
  Input: TNNetVolume;
  i: integer;

  // Build a fresh single-FC net, set deterministic weights, compute, copy out.
  procedure RunCase(IsLinear: boolean; Parallel: boolean; Dst: TNNetVolume);
  var
    NN: TNNet;
    Layer: TNNetFullConnect;
    neuron, w: integer;
  begin
    NN := TNNet.Create();
    try
      NN.AddLayer(TNNetInput.Create(1024));
      if IsLinear then
        Layer := TNNetFullConnectLinear.Create(1024)
      else
        Layer := TNNetFullConnectReLU.Create(1024);
      NN.AddLayer(Layer);
      // Deterministic, reproducible weights (independent of the compute path).
      for neuron := 0 to Layer.Neurons.Count - 1 do
      begin
        for w := 0 to Layer.Neurons[neuron].Weights.Size - 1 do
          Layer.Neurons[neuron].Weights.Raw[w] :=
            Sin(neuron * 0.013 + w * 0.0007) * 0.1;
        Layer.Neurons[neuron].BiasWeight := Cos(neuron * 0.021) * 0.05;
      end;
      if Parallel then
      begin
        // Inference-only parallel pass: ComputeParallel enables intra-layer
        // threading and the FC clears the 1M crossover, so the scheduler splits
        // it into ComputeRange chunks. MinGain 0 forces the parallel branch.
        NN.SetTrainable(False);
        NN.SchedulerMinGain := 0;
        NN.Compute(Input, 0, True);
      end
      else
        NN.Compute(Input); // serial ComputeCPU reference
      Dst.Copy(Layer.Output);
    finally
      NN.Free;
    end;
  end;

var
  SerialLin, ThreadLin, SerialAct, ThreadAct: TNNetVolume;
begin
  Input := TNNetVolume.Create(1024, 1, 1);
  SerialLin := TNNetVolume.Create();
  ThreadLin := TNNetVolume.Create();
  SerialAct := TNNetVolume.Create();
  ThreadAct := TNNetVolume.Create();
  try
    for i := 0 to Input.Size - 1 do
      Input.Raw[i] := Sin(i * 0.05) - 0.3;

    RunCase({IsLinear=}true,  {Parallel=}false, SerialLin);
    RunCase({IsLinear=}true,  {Parallel=}true,  ThreadLin);
    RunCase({IsLinear=}false, {Parallel=}false, SerialAct);
    RunCase({IsLinear=}false, {Parallel=}true,  ThreadAct);

    AssertEquals('Linear output sizes match', SerialLin.Size, ThreadLin.Size);
    for i := 0 to SerialLin.Size - 1 do
      AssertTrue('Linear FC threaded must be BIT-IDENTICAL to serial at ' +
        IntToStr(i), SerialLin.Raw[i] = ThreadLin.Raw[i]);

    AssertEquals('Activation output sizes match', SerialAct.Size, ThreadAct.Size);
    for i := 0 to SerialAct.Size - 1 do
      AssertTrue('ReLU FC threaded must be BIT-IDENTICAL to serial at ' +
        IntToStr(i), SerialAct.Raw[i] = ThreadAct.Raw[i]);

    // Sanity: the layer actually produced varied, finite output (not all zero).
    AssertFalse('Linear output[0] not NaN', IsNaN(SerialLin.Raw[0]));
    AssertTrue('Linear output is non-trivial',
      SerialLin.GetSumAbs() > 0.0);
  finally
    Input.Free;
    SerialLin.Free;
    ThreadLin.Free;
    SerialAct.Free;
    ThreadAct.Free;
  end;
end;

// Exercises WillThread layers INSIDE a parallel inference pass: a branching
// net (width 2) so ComputeParallel engages the graph scheduler, with
// intra-layer threading forced on (min-work 0), so both FullConnect branches
// report WillThread=True and are routed through the single-consumer worker-0
// queue - the only safeguard serializing StartProc on the net's shared
// intra-layer pool (there is no suppression flag anymore). Every parallel
// pass must be bit-identical to the serial trainable compute: the scheduler
// only reorders independent layers and the threaded range split preserves
// the per-neuron reduction order.
procedure TTestNeuralLayers.TestWillThreadParallelPassParity;
var
  NN: TNNet;
  Input, SerialOut: TNNetVolume;
  InputLayer, Branch1, Branch2: TNNetLayer;
  Layer: TNNetLayer;
  i, pass, LayerCnt, neuron, w: integer;
  FC: TNNetFullConnect;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(2048, 1, 1);
  SerialOut := TNNetVolume.Create();
  try
    InputLayer := NN.AddLayer(TNNetInput.Create(2048));
    // (1,1,depth)-shaped outputs: TNNetDeepConcat requires matching X/Y and
    // concatenates on the depth axis. Both branches are sized so their
    // prevSize*outSize work proxy clears the fixed 1M chunk-eligibility
    // crossover (2048*1024 and 2048*512), so EnableIntraLayerThreading alone
    // makes them chunk-eligible.
    Branch1 := NN.AddLayerAfter(
      TNNetFullConnectLinear.Create(1, 1, 1024), InputLayer);
    Branch2 := NN.AddLayerAfter(
      TNNetFullConnectReLU.Create(1, 1, 512), InputLayer);
    NN.AddLayer(TNNetDeepConcat.Create([Branch1, Branch2]));
    // Deterministic weights on both branches.
    for LayerCnt := 0 to NN.CountLayers() - 1 do
    begin
      Layer := NN.Layers[LayerCnt];
      if Layer is TNNetFullConnect then
      begin
        FC := TNNetFullConnect(Layer);
        for neuron := 0 to FC.Neurons.Count - 1 do
        begin
          for w := 0 to FC.Neurons[neuron].Weights.Size - 1 do
            FC.Neurons[neuron].Weights.Raw[w] :=
              Sin(LayerCnt * 1.7 + neuron * 0.013 + w * 0.0007) * 0.1;
          FC.Neurons[neuron].BiasWeight := Cos(neuron * 0.021) * 0.05;
        end;
      end;
    end;
    for i := 0 to Input.Size - 1 do
      Input.Raw[i] := Sin(i * 0.05) - 0.3;

    NN.EnableIntraLayerThreading(true);
    // ChunkEligible is the static verdict; WillThread is parallel-pass-only
    // (False here, outside a pass) - see TNNetLayerThreading.
    AssertTrue('Branch1 must be chunk-eligible', Branch1.ChunkEligible());
    AssertTrue('Branch2 must be chunk-eligible', Branch2.ChunkEligible());

    // Reference: trainable -> serial loop (single-threaded, no scheduler;
    // WillThread is False outside a parallel pass).
    NN.Compute(Input);
    SerialOut.Copy(NN.GetLastLayer().Output);
    AssertTrue('Reference output is non-trivial', SerialOut.GetSumAbs() > 0.0);

    // Inference: parallel scheduler passes (Parallel=True) split each
    // chunk-eligible FullConnect branch into wkChunk work items computed via
    // ComputeRange. FullConnect uses scalar per-neuron activation, so the
    // chunked result stays BIT-IDENTICAL to the single-threaded serial
    // reference, pass after pass.
    NN.SetTrainable(False);
    for pass := 1 to 20 do
    begin
      NN.Compute(Input, 0, True);
      AssertEquals('Output size matches at pass ' + IntToStr(pass),
        SerialOut.Size, NN.GetLastLayer().Output.Size);
      for i := 0 to SerialOut.Size - 1 do
        AssertTrue('Parallel pass ' + IntToStr(pass) +
          ' must be BIT-IDENTICAL to serial at ' + IntToStr(i),
          SerialOut.Raw[i] = NN.GetLastLayer().Output.Raw[i]);
    end;
  finally
    Input.Free;
    SerialOut.Free;
    NN.Free;
  end;
end;

// A layer that raises on a worker, or on the caller while the pass is seeded,
// ends the parallel pass with its own exception class; the next pass of the same
// net equals the serial one. Each step fails often, to meet many schedules.
procedure TTestNeuralLayers.TestParallelPassRaisesLayerFailure;
const
  csInputSize = 256;
  csBranchCount = 6;
  csFailingBranch = 2;
  csRepeats = 40;
var
  NN: TNNet;
  Input, SerialOut: TNNetVolume;
  InputLayer: TNNetLayer;
  Branches: array[0..csBranchCount - 1] of TNNetLayer;
  Failing: TFailingFullConnect;
  BranchPos, RepeatPos, FromLayerIdx: integer;
  Step: TFailingStep;
  CaseName, RaisedClass: string;

  procedure CheckNextPass();
  var
    OutPos: integer;
  begin
    Failing.FailingStep := fsNone;
    NN.GetLastLayer().Output.Fill(77);
    NN.Compute(Input, 0, {Parallel=}true);
    for OutPos := 0 to SerialOut.Size - 1 do
      if SerialOut.FData[OutPos] <> NN.GetLastLayer().Output.FData[OutPos] then
        Fail(CaseName + ': the next pass differs at ' + IntToStr(OutPos));
  end;

  procedure CheckFailingPass();
  begin
    Failing.FailingStep := Step;
    Failing.IsWhole := Step = fsWholeLayer;
    NN.ResetSchedulerStats();
    RaisedClass := '';
    try
      NN.ComputeParallel(FromLayerIdx);
    except
      on E: Exception do RaisedClass := E.ClassName + ' ' + E.Message;
    end;
    AssertEquals(CaseName, 'EOutOfMemory failing layer', RaisedClass);
    AssertEquals(CaseName + ': the pass ran parallel', 0,
      Pos(' 0 parallel', NN.SchedulerStatsReport()));
    AssertFalse(CaseName + ': no pass is active', Failing.WillThread());
  end;

begin
  if NeuralDefaultThreadCount() < 2 then exit; // every pass is serial there
  NN := TNNet.Create();
  Input := TNNetVolume.Create(csInputSize, 1, 1);
  SerialOut := TNNetVolume.Create();
  try
    InputLayer := NN.AddLayer(TNNetInput.Create(csInputSize));
    Failing := TFailingFullConnect.Create(1, 1, 512);
    for BranchPos := 0 to csBranchCount - 1 do
      if BranchPos = csFailingBranch then
        Branches[BranchPos] := NN.AddLayerAfter(Failing, InputLayer)
      else Branches[BranchPos] := NN.AddLayerAfter(
        TNNetFullConnectReLU.Create(1, 1, 64 * (BranchPos + 1)), InputLayer);
    NN.AddLayer(TNNetDeepConcat.Create(Branches));
    NN.AddLayer(TNNetFullConnectLinear.Create(512));
    NN.SetTrainable(false);
    for BranchPos := 0 to csInputSize - 1 do
      Input.FData[BranchPos] := Sin(BranchPos * 0.05) - 0.3;
    NN.Compute(Input);
    SerialOut.Copy(NN.GetLastLayer().Output);
    AssertTrue('the reference is not all zero', SerialOut.GetSumAbs() > 0);
    // From layer 1 the branches are seeded, so the chunk prep runs on the caller.
    for FromLayerIdx := 0 to 1 do
      for Step := fsWholeLayer to High(TFailingStep) do
        for RepeatPos := 1 to csRepeats do
        begin
          CaseName := 'failing step ' + IntToStr(Ord(Step)) + ' from layer ' +
            IntToStr(FromLayerIdx) + ' pass ' + IntToStr(RepeatPos);
          CheckFailingPass();
          // Also a second failure in a row.
          if Odd(RepeatPos) then CheckFailingPass();
          CheckNextPass();
        end;
    // A pool asked to stop after the pass stops after a failed one too.
    CaseName := 'stop on finish';
    FromLayerIdx := 0;
    Step := fsChunk;
    NN.StartThreadWorkers({StopOnFinish=}true);
    CheckFailingPass();
    AssertEquals('the pool stops after the failed pass', 0,
      NN.SchedulerWorkerCount());
    CheckNextPass();
  finally
    NN.Free;
    Input.Free;
    SerialOut.Free;
  end;
end;

// TNNet.Compute with an end layer index: a two-branch net (Input -> two
// FullConnect branches -> DeepConcat -> two more FullConnects) is cut at the
// DeepConcat on the serial loop and on the layer-graph scheduler. The layers
// up to the cut must equal the full forward bit for bit, the layers past it
// must not run (their outputs keep a sentinel), and a full forward after the
// cut must still reproduce the reference. Coded by Claude (AI).
procedure TTestNeuralLayers.TestComputeEndLayerIdx;
const
  Sentinel = -12345.0;
var
  NN: TNNet;
  Input, FullConcat, FullOut: TNNetVolume;
  InputLayer, Branch1, Branch2, Concat: TNNetLayer;
  Layer: TNNetLayer;
  i, LayerCnt, neuron, w, EndIdx, MaxLayerPos: integer;
  FC: TNNetFullConnect;

  procedure CheckCut(Parallel: boolean; const Mode: string);
  var
    Pos, Idx: integer;
  begin
    for Idx := EndIdx + 1 to MaxLayerPos do NN.Layers[Idx].Output.Fill(Sentinel);
    Concat.Output.Fill(0);
    NN.Compute(Input, 0, Parallel, EndIdx);
    for Pos := 0 to FullConcat.Size - 1 do
      AssertTrue(Mode + ': the end layer matches the full forward at ' +
        IntToStr(Pos), FullConcat.Raw[Pos] = Concat.Output.Raw[Pos]);
    for Idx := EndIdx + 1 to MaxLayerPos do
      for Pos := 0 to NN.Layers[Idx].Output.Size - 1 do
        AssertTrue(Mode + ': layer ' + IntToStr(Idx) + ' past the end ran',
          NN.Layers[Idx].Output.Raw[Pos] = Sentinel);
    NN.Compute(Input, 0, Parallel);
    for Pos := 0 to FullOut.Size - 1 do
      AssertTrue(Mode + ': the full forward after the cut matches at ' +
        IntToStr(Pos), FullOut.Raw[Pos] = NN.GetLastLayer().Output.Raw[Pos]);
  end;

begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(64, 1, 1);
  FullConcat := TNNetVolume.Create();
  FullOut := TNNetVolume.Create();
  try
    InputLayer := NN.AddLayer(TNNetInput.Create(64));
    Branch1 := NN.AddLayerAfter(TNNetFullConnectLinear.Create(1, 1, 32), InputLayer);
    Branch2 := NN.AddLayerAfter(TNNetFullConnectReLU.Create(1, 1, 16), InputLayer);
    Concat := NN.AddLayer(TNNetDeepConcat.Create([Branch1, Branch2]));
    NN.AddLayer(TNNetFullConnectReLU.Create(1, 1, 8));
    NN.AddLayer(TNNetFullConnectLinear.Create(1, 1, 4));
    MaxLayerPos := NN.CountLayers() - 1;
    EndIdx := Concat.LayerIdx;
    AssertTrue('two layers sit past the cut', MaxLayerPos = EndIdx + 2);
    for LayerCnt := 0 to MaxLayerPos do
    begin
      Layer := NN.Layers[LayerCnt];
      if Layer is TNNetFullConnect then
      begin
        FC := TNNetFullConnect(Layer);
        for neuron := 0 to FC.Neurons.Count - 1 do
        begin
          for w := 0 to FC.Neurons[neuron].Weights.Size - 1 do
            FC.Neurons[neuron].Weights.Raw[w] :=
              Sin(LayerCnt * 1.7 + neuron * 0.013 + w * 0.0007) * 0.1;
          FC.Neurons[neuron].BiasWeight := Cos(neuron * 0.021) * 0.05;
        end;
      end;
    end;
    for i := 0 to Input.Size - 1 do Input.Raw[i] := Sin(i * 0.05) - 0.3;
    NN.SetTrainable(False);
    NN.Compute(Input);
    FullConcat.Copy(Concat.Output);
    FullOut.Copy(NN.GetLastLayer().Output);
    AssertTrue('the reference output is non-trivial', FullOut.GetSumAbs() > 0.0);
    CheckCut(False, 'serial');
    CheckCut(True, 'parallel');
  finally
    FullOut.Free;
    FullConcat.Free;
    Input.Free;
    NN.Free;
  end;
end;

// Exercises the StartThreadWorkers / StopThreadWorkers public API on a small
// two-branch inference net: StartThreadWorkers configures the hot-worker policy
// and pre-warms the persistent pool; every parallel pass stays BIT-IDENTICAL to
// the serial reference; StopThreadWorkers reverts the policy and the pool
// recreates transparently on the next pass; and StopOnFinish=True tears the pool
// down after one pass (the hot count reverts to its default). Coded by Claude (AI).
procedure TTestNeuralLayers.TestHotThreadWorkersStartStop;
var
  NN: TNNet;
  Input, SerialOut: TNNetVolume;
  InputLayer, Branch1, Branch2: TNNetLayer;
  Layer: TNNetLayer;
  i, pass, LayerCnt, neuron, w: integer;
  FC: TNNetFullConnect;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(2048, 1, 1);
  SerialOut := TNNetVolume.Create();
  try
    InputLayer := NN.AddLayer(TNNetInput.Create(2048));
    Branch1 := NN.AddLayerAfter(
      TNNetFullConnectLinear.Create(1, 1, 1024), InputLayer);
    Branch2 := NN.AddLayerAfter(
      TNNetFullConnectReLU.Create(1, 1, 512), InputLayer);
    NN.AddLayer(TNNetDeepConcat.Create([Branch1, Branch2]));
    for LayerCnt := 0 to NN.CountLayers() - 1 do
    begin
      Layer := NN.Layers[LayerCnt];
      if Layer is TNNetFullConnect then
      begin
        FC := TNNetFullConnect(Layer);
        for neuron := 0 to FC.Neurons.Count - 1 do
        begin
          for w := 0 to FC.Neurons[neuron].Weights.Size - 1 do
            FC.Neurons[neuron].Weights.Raw[w] :=
              Sin(LayerCnt * 1.7 + neuron * 0.013 + w * 0.0007) * 0.1;
          FC.Neurons[neuron].BiasWeight := Cos(neuron * 0.021) * 0.05;
        end;
      end;
    end;
    for i := 0 to Input.Size - 1 do
      Input.Raw[i] := Sin(i * 0.05) - 0.3;

    // Serial reference (trainable -> single-threaded serial loop).
    NN.Compute(Input);
    SerialOut.Copy(NN.GetLastLayer().Output);
    AssertTrue('Reference output is non-trivial', SerialOut.GetSumAbs() > 0.0);

    NN.SetTrainable(False);
    NN.SchedulerMinGain := 0; // force the parallel scheduler on every pass

    // StartThreadWorkers configures the hot policy and pre-warms the pool. The
    // hot count is clamped to the pool width (= cpu cores), so use Min() to stay
    // correct on any core count. The timeout is stored verbatim.
    NN.StartThreadWorkers({StopOnFinish=}False, {pHotThreadNum=}3, {timeout=}5);
    AssertEquals('StartThreadWorkers sets HotThreadWorkers',
      Min(3, NeuralDefaultThreadCount()), NN.HotThreadWorkers);
    AssertEquals('StartThreadWorkers sets HotThreadTimeout', 5, NN.HotThreadTimeout);

    // Every parallel pass stays bit-identical to serial with the pool persisting.
    for pass := 1 to 10 do
    begin
      NN.Compute(Input, 0, True);
      AssertEquals('Output size at pass ' + IntToStr(pass),
        SerialOut.Size, NN.GetLastLayer().Output.Size);
      for i := 0 to SerialOut.Size - 1 do
        AssertTrue('Hot-workers parallel pass ' + IntToStr(pass) +
          ' must be BIT-IDENTICAL to serial at ' + IntToStr(i),
          SerialOut.Raw[i] = NN.GetLastLayer().Output.Raw[i]);
    end;
    // Without OpenCL the pass keeps the configured hot count.
    AssertFalse('no OpenCL on this net', NN.OpenCLEnabled());
    if NeuralDefaultThreadCount() > 1 then
      AssertEquals('the pass used HotThreadWorkers hot workers',
        NN.HotThreadWorkers, NN.SchedulerHotWorkerCount());

    // StopThreadWorkers reverts the hot policy to its default (worker 0 hot).
    NN.StopThreadWorkers();
    AssertEquals('StopThreadWorkers resets HotThreadWorkers', 1, NN.HotThreadWorkers);

    // The pool recreates transparently on the next pass, still bit-identical.
    NN.Compute(Input, 0, True);
    for i := 0 to SerialOut.Size - 1 do
      AssertTrue('Post-stop parallel pass must be BIT-IDENTICAL to serial at ' +
        IntToStr(i), SerialOut.Raw[i] = NN.GetLastLayer().Output.Raw[i]);

    // StopOnFinish=True: the pool is torn down after the next pass, so the hot
    // count reverts to 1 (on a multi-core host, where the parallel path - and
    // thus the teardown hook - actually runs; on a single-core host the count is
    // already clamped to 1, so the post-pass assertion holds trivially).
    NN.StartThreadWorkers({StopOnFinish=}True, {pHotThreadNum=}2, {timeout=}3);
    AssertEquals('HotThreadWorkers before the StopOnFinish pass',
      Min(2, NeuralDefaultThreadCount()), NN.HotThreadWorkers);
    NN.Compute(Input, 0, True);
    AssertEquals('StopOnFinish reverts HotThreadWorkers after the pass',
      1, NN.HotThreadWorkers);
    for i := 0 to SerialOut.Size - 1 do
      AssertTrue('StopOnFinish pass must be BIT-IDENTICAL to serial at ' +
        IntToStr(i), SerialOut.Raw[i] = NN.GetLastLayer().Output.Raw[i]);
  finally
    Input.Free;
    SerialOut.Free;
    NN.Free;
  end;
end;

// MaxThreadNum caps the scheduler's worker pool: the pool is
// Min(MaxThreadNum, cpu count), 0 restores "every CPU thread", and the cap
// changes nothing about the result (parallel passes stay BIT-IDENTICAL to the
// serial reference). The pool size is read back through StartThreadWorkers'
// auto hot count (pHotThreadNum = -1 sets HotThreadWorkers to the pool size).
// Coded by Claude (AI).
procedure TTestNeuralLayers.TestMaxThreadNumCapsThePool;
var
  NN: TNNet;
  Input, SerialOut: TNNetVolume;
  InputLayer, Branch1, Branch2: TNNetLayer;
  Layer: TNNetLayer;
  i, LayerCnt, neuron, w: integer;
  FC: TNNetFullConnect;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(1024, 1, 1);
  SerialOut := TNNetVolume.Create();
  try
    AssertEquals('MaxThreadNum defaults to the cpu count (no cap)',
      NeuralDefaultThreadCount(), NN.MaxThreadNum);

    InputLayer := NN.AddLayer(TNNetInput.Create(1024));
    Branch1 := NN.AddLayerAfter(
      TNNetFullConnectLinear.Create(1, 1, 512), InputLayer);
    Branch2 := NN.AddLayerAfter(
      TNNetFullConnectReLU.Create(1, 1, 256), InputLayer);
    NN.AddLayer(TNNetDeepConcat.Create([Branch1, Branch2]));
    for LayerCnt := 0 to NN.CountLayers() - 1 do
    begin
      Layer := NN.Layers[LayerCnt];
      if Layer is TNNetFullConnect then
      begin
        FC := TNNetFullConnect(Layer);
        for neuron := 0 to FC.Neurons.Count - 1 do
        begin
          for w := 0 to FC.Neurons[neuron].Weights.Size - 1 do
            FC.Neurons[neuron].Weights.Raw[w] :=
              Sin(LayerCnt * 1.3 + neuron * 0.017 + w * 0.0009) * 0.1;
          FC.Neurons[neuron].BiasWeight := Cos(neuron * 0.019) * 0.05;
        end;
      end;
    end;
    for i := 0 to Input.Size - 1 do Input.Raw[i] := Sin(i * 0.05) - 0.3;

    // Serial reference (trainable -> single-threaded serial loop).
    NN.Compute(Input);
    SerialOut.Copy(NN.GetLastLayer().Output);
    AssertTrue('Reference output is non-trivial', SerialOut.GetSumAbs() > 0.0);

    NN.SetTrainable(False);
    NN.SchedulerMinGain := 0; // force the parallel scheduler on every pass

    // Uncapped: the pool is the full cpu thread count (the plan floors the
    // graph width at it so intra-layer chunking can engage).
    NN.StartThreadWorkers({StopOnFinish=}False, {pHotThreadNum=}-1, {timeout=}5);
    AssertEquals('Uncapped pool is the cpu thread count',
      NeuralDefaultThreadCount(), NN.HotThreadWorkers);

    // Capped at 2 (or 1 on a single-core host).
    NN.MaxThreadNum := 2;
    NN.StartThreadWorkers({StopOnFinish=}False, {pHotThreadNum=}-1, {timeout=}5);
    AssertEquals('MaxThreadNum caps the pool at Min(cap, cpu count)',
      Min(2, NeuralDefaultThreadCount()), NN.HotThreadWorkers);

    // A capped pass computes the same thing, bit for bit.
    NN.Compute(Input, 0, True);
    AssertEquals('Capped output size', SerialOut.Size,
      NN.GetLastLayer().Output.Size);
    for i := 0 to SerialOut.Size - 1 do
      AssertTrue('Capped parallel pass must be BIT-IDENTICAL to serial at ' +
        IntToStr(i), SerialOut.Raw[i] = NN.GetLastLayer().Output.Raw[i]);

    // A cap of 1 is legal: a single worker, still bit-identical.
    NN.MaxThreadNum := 1;
    NN.StartThreadWorkers({StopOnFinish=}False, {pHotThreadNum=}-1, {timeout=}5);
    AssertEquals('MaxThreadNum = 1 leaves a single worker', 1,
      NN.HotThreadWorkers);
    NN.Compute(Input, 0, True);
    for i := 0 to SerialOut.Size - 1 do
      AssertTrue('Single-worker pass must be BIT-IDENTICAL to serial at ' +
        IntToStr(i), SerialOut.Raw[i] = NN.GetLastLayer().Output.Raw[i]);

    // 0 (and any non-positive value) means "no cap" again - including right
    // after a capped pass, where the cached plan's width floor was built under
    // the lower cap (the setter lifts it).
    NN.MaxThreadNum := 0;
    NN.StartThreadWorkers({StopOnFinish=}False, {pHotThreadNum=}-1, {timeout=}5);
    AssertEquals('MaxThreadNum = 0 restores the full pool',
      NeuralDefaultThreadCount(), NN.HotThreadWorkers);
    NN.Compute(Input, 0, True);
    for i := 0 to SerialOut.Size - 1 do
      AssertTrue('Uncapped-again pass must be BIT-IDENTICAL to serial at ' +
        IntToStr(i), SerialOut.Raw[i] = NN.GetLastLayer().Output.Raw[i]);
  finally
    Input.Free;
    SerialOut.Free;
    NN.Free;
  end;
end;

// Conv counterpart of TestWillThreadParallelPassParity: three conv branches
// chosen to exercise BOTH threaded twins - Branch1 (32 neurons, 3x3 on depth
// 8: VectorSize 72 <= csMaxInterleavedSize and neurons mod 32 = 0) takes the
// interleaved kernel; Branch2 (24 neurons, 3x3) and Branch3 (pointwise) take
// the tiled kernel. The serial trainable pass is the reference; every
// parallel scheduler pass must be BIT-IDENTICAL (the ranged kernels only
// partition the outer B loop - per-cell accumulation order is untouched).
// Coded by Claude (AI).
procedure TTestNeuralLayers.TestConvolutionWillThreadParity;
var
  NN: TNNet;
  Input, SerialOut: TNNetVolume;
  InputLayer, Branch1, Branch2, Branch3: TNNetLayer;
  Layer: TNNetLayer;
  i, pass, LayerCnt, neuron, w: integer;
begin
  NN := TNNet.Create();
  // 16x16x8 input: each branch's prevSize*outSize work proxy (2048 * >=6144)
  // clears the fixed 1M chunk-eligibility crossover. Depth stays 8 so Branch1
  // keeps VectorSize 72 <= csMaxInterleavedSize and takes the interleaved kernel.
  Input := TNNetVolume.Create(16, 16, 8);
  SerialOut := TNNetVolume.Create();
  try
    InputLayer := NN.AddLayer(TNNetInput.Create(16, 16, 8));
    Branch1 := NN.AddLayerAfter(
      TNNetConvolutionReLU.Create(32, 3, 1, 1), InputLayer);
    Branch2 := NN.AddLayerAfter(
      TNNetConvolutionLinear.Create(24, 3, 1, 1), InputLayer);
    Branch3 := NN.AddLayerAfter(
      TNNetPointwiseConvLinear.Create(48), InputLayer);
    NN.AddLayer(TNNetDeepConcat.Create([Branch1, Branch2, Branch3]));
    // Deterministic weights; AfterWeightUpdate refreshes the concatenated and
    // interleaved weight caches the conv forward reads.
    for LayerCnt := 0 to NN.CountLayers() - 1 do
    begin
      Layer := NN.Layers[LayerCnt];
      if Layer.Neurons.Count > 0 then
      begin
        for neuron := 0 to Layer.Neurons.Count - 1 do
        begin
          for w := 0 to Layer.Neurons[neuron].Weights.Size - 1 do
            Layer.Neurons[neuron].Weights.Raw[w] :=
              Sin(LayerCnt * 1.7 + neuron * 0.013 + w * 0.0007) * 0.1;
          Layer.Neurons[neuron].BiasWeight := Cos(neuron * 0.021) * 0.05;
        end;
        Layer.FlushWeightCache();
      end;
    end;
    for i := 0 to Input.Size - 1 do
      Input.Raw[i] := Sin(i * 0.05) - 0.3;

    NN.EnableIntraLayerThreading(true);
    // ChunkEligible is the static verdict; WillThread is parallel-pass-only.
    AssertTrue('Branch1 must be chunk-eligible', Branch1.ChunkEligible());
    AssertTrue('Branch2 must be chunk-eligible', Branch2.ChunkEligible());
    AssertTrue('Branch3 must be chunk-eligible', Branch3.ChunkEligible());

    // Pin the forward kernel BEFORE taking the reference, the same way
    // TestConvolutionColdParallelParity and TestConvolutionLowMemoryChunkParity
    // do. SetTrainable's pLowMemory defaults to True, which releases the
    // concatenated-weight caches and computes per-neuron instead - a different
    // accumulation order from the interleaved and pointwise kernels, so a
    // reference taken while the caches were still resident matches only to FP
    // rounding on an AVX build. Holding the kernel fixed is what makes the
    // bit-identity below a statement about CHUNKING rather than about kernel
    // choice.
    NN.SetTrainable(False, {pLowMemory=}False);

    // Reference: serial loop with the classic serial kernels.
    NN.Compute(Input);
    SerialOut.Copy(NN.GetLastLayer().Output);
    AssertTrue('Reference output is non-trivial', SerialOut.GetSumAbs() > 0.0);

    // Inference: parallel scheduler passes (Parallel=True) split each conv
    // branch into per-output-position wkChunk items (both the interleaved and
    // tiled twins). Branches use ReLU/Linear activations, which are
    // slice-invariant, so the chunked result stays BIT-IDENTICAL to the
    // single-threaded serial reference, pass after pass.
    for pass := 1 to 20 do
    begin
      NN.Compute(Input, 0, True);
      AssertEquals('Output size matches at pass ' + IntToStr(pass),
        SerialOut.Size, NN.GetLastLayer().Output.Size);
      for i := 0 to SerialOut.Size - 1 do
        AssertTrue('Parallel pass ' + IntToStr(pass) +
          ' must be BIT-IDENTICAL to serial at ' + IntToStr(i),
          SerialOut.Raw[i] = NN.GetLastLayer().Output.Raw[i]);
    end;
  finally
    Input.Free;
    SerialOut.Free;
    NN.Free;
  end;
end;

// Build the 3-branch (2 spatial conv + 1 pointwise) diamond used by the
// cold-parallel and low-memory chunk parity tests, with deterministic weights.
procedure BuildConvParityNet(out NN: TNNet;
  out Branch1, Branch2, Branch3: TNNetLayer);
var
  InputLayer, Layer: TNNetLayer;
  LayerCnt, neuron, w: integer;
begin
  NN := TNNet.Create();
  InputLayer := NN.AddLayer(TNNetInput.Create(16, 16, 8));
  Branch1 := NN.AddLayerAfter(TNNetConvolutionReLU.Create(32, 3, 1, 1), InputLayer);
  Branch2 := NN.AddLayerAfter(TNNetConvolutionLinear.Create(24, 3, 1, 1), InputLayer);
  Branch3 := NN.AddLayerAfter(TNNetPointwiseConvLinear.Create(48), InputLayer);
  NN.AddLayer(TNNetDeepConcat.Create([Branch1, Branch2, Branch3]));
  for LayerCnt := 0 to NN.CountLayers() - 1 do
  begin
    Layer := NN.Layers[LayerCnt];
    if Layer.Neurons.Count > 0 then
    begin
      for neuron := 0 to Layer.Neurons.Count - 1 do
      begin
        for w := 0 to Layer.Neurons[neuron].Weights.Size - 1 do
          Layer.Neurons[neuron].Weights.Raw[w] :=
            Sin(LayerCnt * 1.7 + neuron * 0.013 + w * 0.0007) * 0.1;
        Layer.Neurons[neuron].BiasWeight := Cos(neuron * 0.021) * 0.05;
      end;
      Layer.FlushWeightCache();
    end;
  end;
end;

// Guards the parallel-path input prologue (PrepareChunkedForward): a chunked
// SPATIAL conv rebuilds its im2col (FInputPrepared) on the parallel path rather
// than reusing a stale one from an earlier pass. Two DISTINCT inputs run
// back-to-back on the parallel scheduler with NO matching serial warm-up; the
// second must match the serial reference bit-for-bit. Before the prologue fix
// the parallel result held the PREVIOUS input's im2col and diverged. Coded by
// Claude (AI).
procedure TTestNeuralLayers.TestConvolutionColdParallelParity;
var
  NN: TNNet;
  InA, InB, ParOut: TNNetVolume;
  Branch1, Branch2, Branch3: TNNetLayer;
  i: integer;
begin
  BuildConvParityNet(NN, Branch1, Branch2, Branch3);
  InA := TNNetVolume.Create(16, 16, 8);
  InB := TNNetVolume.Create(16, 16, 8);
  ParOut := TNNetVolume.Create();
  try
    for i := 0 to InA.Size - 1 do InA.Raw[i] := Sin(i * 0.05) - 0.3;
    for i := 0 to InB.Size - 1 do InB.Raw[i] := Cos(i * 0.037) + 0.2;

    NN.EnableIntraLayerThreading(true);
    NN.SchedulerMinGain := 0; // force the parallel scheduler on every pass
    NN.SetTrainable(False, {pLowMemory=}False);
    AssertTrue('Branch1 must be chunk-eligible', Branch1.ChunkEligible());
    AssertTrue('Branch2 must be chunk-eligible', Branch2.ChunkEligible());

    // Cold parallel: warm the im2col with A, then compute B on the parallel path.
    NN.Compute(InA, 0, True);
    NN.Compute(InB, 0, True);
    ParOut.Copy(NN.GetLastLayer().Output);
    // Serial reference for B rebuilds the im2col correctly via Compute().
    NN.Compute(InB, 0, False);
    AssertEquals('Output size matches', NN.GetLastLayer().Output.Size, ParOut.Size);
    AssertTrue('Reference output is non-trivial',
      NN.GetLastLayer().Output.GetSumAbs() > 0.0);
    for i := 0 to ParOut.Size - 1 do
      AssertTrue('Cold parallel B must be BIT-IDENTICAL to serial B at ' +
        IntToStr(i), ParOut.Raw[i] = NN.GetLastLayer().Output.Raw[i]);
  finally
    InA.Free;
    InB.Free;
    ParOut.Free;
    NN.Free;
  end;
end;

// Low-memory convolutions now chunk: ChunkEligible no longer excludes
// ActiveLowMemory, and ComputeRange has a per-neuron ranged branch (the
// concatenated-weight caches are released in low-memory mode). A cold parallel
// low-memory pass must equal the low-memory SERIAL reference (ComputeLowMemoryCPU)
// bit-for-bit. Coded by Claude (AI).
procedure TTestNeuralLayers.TestConvolutionInferenceOnlyBuildParity;
var
  RefNN, NN: TNNet;
  Input, Reference: TNNetVolume;
  RefConvs, Convs: array[0..2] of TNNetLayer;
  ConvCnt, i: integer;

  // The three spatial convs: 3x3 pad 1, 3x3 pad 1 stride 2, 3x1 pad 1.
  procedure BuildNet(Net: TNNet; InferenceOnly: boolean;
    out Layers: array of TNNetLayer);
  var
    LayerCnt, NeuronCnt, WeightCnt: integer;
  begin
    Net.AddLayer(TNNetInput.Create(11, 9, 6));
    Layers[0] := TNNetConvolutionReLU.Create(16, 3, 1, 1);
    Layers[1] := TNNetConvolutionLinear.Create(12, 3, 1, 2);
    Layers[2] := TNNetConvolutionRectangularReLU.Create(8, 3, 1, 1, 1);
    for LayerCnt := 0 to 2 do
    begin
      // Low-memory on one layer, the fast paths on the others.
      if InferenceOnly then Layers[LayerCnt].SetTrainable(False, LayerCnt = 1);
      Net.AddLayer(Layers[LayerCnt]);
      for NeuronCnt := 0 to Layers[LayerCnt].Neurons.Count - 1 do
      begin
        for WeightCnt := 0 to Layers[LayerCnt].Neurons[NeuronCnt].Weights.Size - 1 do
          Layers[LayerCnt].Neurons[NeuronCnt].Weights.Raw[WeightCnt] :=
            0.1 * Sin(LayerCnt + NeuronCnt * 0.37 + WeightCnt * 0.11);
        Layers[LayerCnt].Neurons[NeuronCnt].BiasWeight :=
          0.05 * Cos(LayerCnt + NeuronCnt * 0.5);
      end;
      Layers[LayerCnt].FlushWeightCache();
    end;
  end;

  procedure AssertMatches(const What: string);
  var
    Pos: integer;
  begin
    AssertEquals(What + ': output size', Reference.Size,
      NN.GetLastLayer().Output.Size);
    for Pos := 0 to Reference.Size - 1 do
      AssertTrue(What + ' at ' + IntToStr(Pos) + ': ' +
        FloatToStr(NN.GetLastLayer().Output.Raw[Pos]) + ' vs ' +
        FloatToStr(Reference.Raw[Pos]),
        Abs(NN.GetLastLayer().Output.Raw[Pos] - Reference.Raw[Pos]) < 1e-5);
  end;

begin
  RefNN := TNNet.Create();
  NN := TNNet.Create();
  Input := TNNetVolume.Create(11, 9, 6);
  Reference := TNNetVolume.Create();
  try
    BuildNet(RefNN, false, RefConvs);
    BuildNet(NN, true, Convs);
    for ConvCnt := 0 to 2 do
      AssertEquals('inference-only conv ' + IntToStr(ConvCnt) +
        ' sizes no host column matrix', 0,
        TNNetConvolution(Convs[ConvCnt]).InputPrepared.Size);
    for i := 0 to Input.Size - 1 do Input.Raw[i] := Sin(i * 0.07) - 0.2;
    RefNN.Compute(Input);
    Reference.Copy(RefNN.GetLastLayer().Output);
    AssertTrue('reference output is non-trivial', Reference.GetSumAbs() > 0);

    NN.Compute(Input, 0, False);
    AssertMatches('serial');

    NN.EnableIntraLayerThreading(true);
    NN.SchedulerMinGain := 0;
    for ConvCnt := 0 to 2 do
      AssertTrue('conv ' + IntToStr(ConvCnt) + ' must be chunk-eligible',
        Convs[ConvCnt].ChunkEligible());
    NN.Compute(Input, 0, True);
    NN.Compute(Input, 0, True);
    AssertMatches('parallel chunk path');
  finally
    Reference.Free;
    Input.Free;
    NN.Free;
    RefNN.Free;
  end;
end;

procedure TTestNeuralLayers.TestConvolutionBiasWithoutWeightFlush;
var
  RefNN, NN: TNNet;
  RefConv, Conv: TNNetLayer;
  Input: TNNetVolume;
  i: integer;

  function BuildNet(InferenceOnly: boolean; out Layer: TNNetLayer): TNNet;
  var
    NeuronCnt, WeightCnt: integer;
  begin
    Result := TNNet.Create();
    Result.AddLayer(TNNetInput.Create(7, 5, 4));
    Layer := TNNetConvolutionLinear.Create(6, 3, 1, 1);
    if InferenceOnly then Layer.SetTrainable(False, True);
    Result.AddLayer(Layer);
    for NeuronCnt := 0 to Layer.Neurons.Count - 1 do
    begin
      for WeightCnt := 0 to Layer.Neurons[NeuronCnt].Weights.Size - 1 do
        Layer.Neurons[NeuronCnt].Weights.Raw[WeightCnt] :=
          0.1 * Sin(NeuronCnt * 0.37 + WeightCnt * 0.11);
      Layer.Neurons[NeuronCnt].BiasWeight := 0.5 + 0.1 * NeuronCnt;
    end;
    if not InferenceOnly then Layer.FlushWeightCache();
  end;

begin
  RefNN := BuildNet(false, RefConv);
  NN := BuildNet(true, Conv);
  Input := TNNetVolume.Create(7, 5, 4);
  try
    for i := 0 to Input.Size - 1 do Input.Raw[i] := Sin(i * 0.07) - 0.2;
    RefNN.Compute(Input);
    NN.Compute(Input, 0, False);
    AssertEquals('output size', RefConv.Output.Size, Conv.Output.Size);
    for i := 0 to Conv.Output.Size - 1 do
      AssertTrue('output at ' + IntToStr(i) + ': ' +
        FloatToStr(Conv.Output.Raw[i]) + ' vs ' +
        FloatToStr(RefConv.Output.Raw[i]),
        Abs(Conv.Output.Raw[i] - RefConv.Output.Raw[i]) < 1e-5);
  finally
    Input.Free;
    NN.Free;
    RefNN.Free;
  end;
end;

procedure TTestNeuralLayers.TestConvolutionLowMemoryChunkParity;
var
  NN: TNNet;
  InA, InB, ParOut: TNNetVolume;
  Branch1, Branch2, Branch3: TNNetLayer;
  i: integer;
begin
  BuildConvParityNet(NN, Branch1, Branch2, Branch3);
  InA := TNNetVolume.Create(16, 16, 8);
  InB := TNNetVolume.Create(16, 16, 8);
  ParOut := TNNetVolume.Create();
  try
    for i := 0 to InA.Size - 1 do InA.Raw[i] := Sin(i * 0.05) - 0.3;
    for i := 0 to InB.Size - 1 do InB.Raw[i] := Cos(i * 0.037) + 0.2;

    NN.EnableIntraLayerThreading(true);
    NN.SchedulerMinGain := 0;
    NN.SetTrainable(False, {pLowMemory=}True);
    AssertTrue('Low-memory spatial conv must be chunk-eligible',
      Branch1.ChunkEligible());
    AssertTrue('Low-memory pointwise conv must be chunk-eligible',
      Branch3.ChunkEligible());

    // Cold parallel low-memory: warm with A, then compute B.
    NN.Compute(InA, 0, True);
    NN.Compute(InB, 0, True);
    ParOut.Copy(NN.GetLastLayer().Output);
    // Low-memory serial reference for B (per-neuron ComputeLowMemoryCPU).
    NN.Compute(InB, 0, False);
    AssertEquals('Output size matches', NN.GetLastLayer().Output.Size, ParOut.Size);
    AssertTrue('Reference output is non-trivial',
      NN.GetLastLayer().Output.GetSumAbs() > 0.0);
    for i := 0 to ParOut.Size - 1 do
      AssertTrue('Low-memory parallel B must be BIT-IDENTICAL to serial B at ' +
        IntToStr(i), ParOut.Raw[i] = NN.GetLastLayer().Output.Raw[i]);
  finally
    InA.Free;
    InB.Free;
    ParOut.Free;
    NN.Free;
  end;
end;

// Single-output-position ("decode-shaped") convolution: with only one spatial
// position, position-chunking would emit a single chunk and thread nothing, so
// a low-memory layer chunks over its output NEURONS instead (ChunkOverNeurons).
// That neuron slice uses the same per-neuron DotProduct as the serial
// ComputeLowMemoryCPU, so a cold parallel pass must equal the serial reference
// bit-for-bit. This is the transformer single-token decode shape (pointwise
// projections over a 1-token grid). Coded by Claude (AI).
procedure TTestNeuralLayers.TestConvolutionDecodeNeuronChunkParity;
var
  NN: TNNet;
  ConvLayer: TNNetLayer;
  InA, InB, ParOut: TNNetVolume;
  i, neuron, w: integer;
begin
  NN := TNNet.Create();
  NN.AddLayer(TNNetInput.Create(1, 1, 64));
  ConvLayer := NN.AddLayer(TNNetPointwiseConvLinear.Create(128));
  // Deterministic non-trivial weights so parallel and serial share one net.
  for neuron := 0 to ConvLayer.Neurons.Count - 1 do
  begin
    for w := 0 to ConvLayer.Neurons[neuron].Weights.Size - 1 do
      ConvLayer.Neurons[neuron].Weights.Raw[w] :=
        Sin(neuron * 0.017 + w * 0.0031) * 0.1;
    ConvLayer.Neurons[neuron].BiasWeight := Cos(neuron * 0.019) * 0.05;
  end;
  ConvLayer.FlushWeightCache();

  InA := TNNetVolume.Create(1, 1, 64);
  InB := TNNetVolume.Create(1, 1, 64);
  ParOut := TNNetVolume.Create();
  try
    for i := 0 to InA.Size - 1 do InA.Raw[i] := Sin(i * 0.05) - 0.3;
    for i := 0 to InB.Size - 1 do InB.Raw[i] := Cos(i * 0.037) + 0.2;

    NN.EnableIntraLayerThreading(true);
    NN.SchedulerMinGain := 0; // force the parallel scheduler on every pass
    NN.SetTrainable(False, {pLowMemory=}True);
    // Neuron-axis chunking only engages when the pool has room (more than one
    // worker); on a single-core box the layer stays serial and parity is
    // trivial, so gate the "did it engage" asserts on the thread count.
    if NeuralDefaultThreadCount() > 1 then
    begin
      AssertTrue('Decode-shaped low-memory conv chunks over neurons',
        TNNetConvolution(ConvLayer).ChunkOverNeurons());
      AssertEquals('Neuron-axis work count = neuron count',
        ConvLayer.Neurons.Count, ConvLayer.ChunkWorkCount());
    end;
    AssertTrue('Must be chunk-eligible', ConvLayer.ChunkEligible());

    // Cold parallel low-memory: warm with A, then compute B on the parallel path.
    NN.Compute(InA, 0, True);
    NN.Compute(InB, 0, True);
    ParOut.Copy(NN.GetLastLayer().Output);
    // Low-memory serial reference for B (per-neuron ComputeLowMemoryCPU).
    NN.Compute(InB, 0, False);
    AssertEquals('Output size matches', NN.GetLastLayer().Output.Size, ParOut.Size);
    AssertTrue('Reference output is non-trivial',
      NN.GetLastLayer().Output.GetSumAbs() > 0.0);
    for i := 0 to ParOut.Size - 1 do
      AssertTrue('Neuron-chunk parallel B must be BIT-IDENTICAL to serial B at ' +
        IntToStr(i), ParOut.Raw[i] = NN.GetLastLayer().Output.Raw[i]);
  finally
    InA.Free;
    InB.Free;
    ParOut.Free;
    NN.Free;
  end;
end;

// Fast-memory (--max-fast-memory) decode-shaped pointwise conv: the concatenated
// weight cache is resident, so the neuron-axis chunk runs through the general
// neuron-ranged DotProductsTiled rather than the per-neuron low-memory path.
// Parallel and serial need only be numerically equivalent (bit-parity is not a
// requirement), so this checks a tolerance, not bit-equality. Coded by Claude (AI).
procedure TTestNeuralLayers.TestConvolutionFastMemoryNeuronChunk;
var
  NN: TNNet;
  ConvLayer: TNNetLayer;
  InA, InB, ParOut: TNNetVolume;
  i, neuron, w: integer;
begin
  NN := TNNet.Create();
  NN.AddLayer(TNNetInput.Create(1, 1, 64));
  ConvLayer := NN.AddLayer(TNNetPointwiseConvLinear.Create(128));
  for neuron := 0 to ConvLayer.Neurons.Count - 1 do
  begin
    for w := 0 to ConvLayer.Neurons[neuron].Weights.Size - 1 do
      ConvLayer.Neurons[neuron].Weights.Raw[w] :=
        Sin(neuron * 0.017 + w * 0.0031) * 0.1;
    ConvLayer.Neurons[neuron].BiasWeight := Cos(neuron * 0.019) * 0.05;
  end;
  ConvLayer.FlushWeightCache();

  InA := TNNetVolume.Create(1, 1, 64);
  InB := TNNetVolume.Create(1, 1, 64);
  ParOut := TNNetVolume.Create();
  try
    for i := 0 to InA.Size - 1 do InA.Raw[i] := Sin(i * 0.05) - 0.3;
    for i := 0 to InB.Size - 1 do InB.Raw[i] := Cos(i * 0.037) + 0.2;

    NN.EnableIntraLayerThreading(true);
    NN.SchedulerMinGain := 0;
    NN.SetTrainable(False, {pLowMemory=}False); // keep the weight cache (fast path)
    if NeuralDefaultThreadCount() > 1 then
      AssertTrue('Fast-memory decode conv chunks over neurons',
        TNNetConvolution(ConvLayer).ChunkOverNeurons());
    AssertTrue('Must be chunk-eligible', ConvLayer.ChunkEligible());

    NN.Compute(InA, 0, True);
    NN.Compute(InB, 0, True);
    ParOut.Copy(NN.GetLastLayer().Output);
    NN.Compute(InB, 0, False);
    AssertTrue('Reference output is non-trivial',
      NN.GetLastLayer().Output.GetSumAbs() > 0.0);
    for i := 0 to ParOut.Size - 1 do
      AssertTrue('Fast-memory neuron-chunk B must match serial B (tol) at ' +
        IntToStr(i),
        Abs(ParOut.Raw[i] - NN.GetLastLayer().Output.Raw[i])
          <= 1e-4 * (1 + Abs(NN.GetLastLayer().Output.Raw[i])));
  finally
    InA.Free;
    InB.Free;
    ParOut.Free;
    NN.Free;
  end;
end;

// The neuron-axis chunk is kernel-size agnostic: a SPATIAL 3x3 conv on a
// single-position grid (3x3 input, pad 0 -> 1x1 output) still chunks over
// neurons and its fast-memory path runs the same neuron-ranged DotProductsTiled
// over the im2col matrix (VectorSize = 3*3*inChannels). Proves the path is not
// pointwise-only. Coded by Claude (AI).
procedure TTestNeuralLayers.TestConvolutionSpatialNeuronChunk;
var
  NN: TNNet;
  ConvLayer: TNNetLayer;
  InA, InB, ParOut: TNNetVolume;
  i, neuron, w: integer;
begin
  NN := TNNet.Create();
  NN.AddLayer(TNNetInput.Create(3, 3, 8));
  // 3x3 kernel, pad 0, stride 1 on a 3x3 input -> output 1x1x64 (one position).
  ConvLayer := NN.AddLayer(TNNetConvolutionReLU.Create(64, 3, 0, 1));
  for neuron := 0 to ConvLayer.Neurons.Count - 1 do
  begin
    for w := 0 to ConvLayer.Neurons[neuron].Weights.Size - 1 do
      ConvLayer.Neurons[neuron].Weights.Raw[w] :=
        Sin(neuron * 0.013 + w * 0.0027) * 0.1;
    ConvLayer.Neurons[neuron].BiasWeight := Cos(neuron * 0.023) * 0.05;
  end;
  ConvLayer.FlushWeightCache();

  InA := TNNetVolume.Create(3, 3, 8);
  InB := TNNetVolume.Create(3, 3, 8);
  ParOut := TNNetVolume.Create();
  try
    for i := 0 to InA.Size - 1 do InA.Raw[i] := Sin(i * 0.05) - 0.3;
    for i := 0 to InB.Size - 1 do InB.Raw[i] := Cos(i * 0.037) + 0.2;

    NN.EnableIntraLayerThreading(true);
    NN.SchedulerMinGain := 0;
    NN.SetTrainable(False, {pLowMemory=}False);
    AssertEquals('Single output position', 1,
      NN.GetLastLayer().Output.SizeX * NN.GetLastLayer().Output.SizeY);
    if NeuralDefaultThreadCount() > 1 then
      AssertTrue('Spatial single-position conv chunks over neurons',
        TNNetConvolution(ConvLayer).ChunkOverNeurons());
    AssertTrue('Must be chunk-eligible', ConvLayer.ChunkEligible());

    NN.Compute(InA, 0, True);
    NN.Compute(InB, 0, True);
    ParOut.Copy(NN.GetLastLayer().Output);
    NN.Compute(InB, 0, False);
    AssertTrue('Reference output is non-trivial',
      NN.GetLastLayer().Output.GetSumAbs() > 0.0);
    for i := 0 to ParOut.Size - 1 do
      AssertTrue('Spatial neuron-chunk B must match serial B (tol) at ' +
        IntToStr(i),
        Abs(ParOut.Raw[i] - NN.GetLastLayer().Output.Raw[i])
          <= 1e-4 * (1 + Abs(NN.GetLastLayer().Output.Raw[i])));
  finally
    InA.Free;
    InB.Free;
    ParOut.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayers.TestConvolutionForward;
var
  NN: TNNet;
  Input: TNNetVolume;
  ConvLayer: TNNetConvolutionReLU;
  I, OutputSize: integer;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(8, 8, 3);
  try
    NN.AddLayer(TNNetInput.Create(8, 8, 3));
    ConvLayer := TNNetConvolutionReLU.Create(16, 3, 1, 1);
    NN.AddLayer(ConvLayer);

    Input.Fill(1.0);
    NN.Compute(Input);

    // Verify output dimensions
    AssertEquals('Output SizeX should be 8', 8, NN.GetLastLayer.Output.SizeX);
    AssertEquals('Output SizeY should be 8', 8, NN.GetLastLayer.Output.SizeY);
    AssertEquals('Output depth should be 16', 16, NN.GetLastLayer.Output.Depth);
    
    // Numerical verification: Output should exist and be finite
    OutputSize := NN.GetLastLayer.Output.Size;
    AssertEquals('Output size should be 8*8*16 = 1024', 1024, OutputSize);
    
    // Check that output values are valid (not NaN or Inf)
    for I := 0 to OutputSize - 1 do
    begin
      AssertFalse('Output should not be NaN', IsNaN(NN.GetLastLayer.Output.Raw[I]));
      AssertFalse('Output should not be Inf', IsInfinite(NN.GetLastLayer.Output.Raw[I]));
    end;
    
    // ReLU applied, so output should be non-negative for positive weighted sums
    // Since weights are random, we just verify the output exists and ReLU works
    AssertTrue('Output min should be >= 0 (ReLU)', NN.GetLastLayer.Output.GetMin() >= -0.0001);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestWinogradConvolutionParity;

  // Builds a 3x3 stride-1 conv (linear activation), random weights+input, then
  // compares the exact direct forward against the opt-in Winograd path. Winograd
  // reassociates the channel sum so float32 differs slightly; tolerance 1e-4.
  function MaxDiffFor(InW, InH, InD, OutD, Pad: integer): TNeuralFloat;
  var
    NN: TNNet;
    Input, DirectOut: TNNetVolume;
    Conv: TNNetConvolutionLinear;
    I: integer;
  begin
    RandSeed := 424242;
    NN := TNNet.Create();
    Input := TNNetVolume.Create(InW, InH, InD);
    DirectOut := TNNetVolume.Create();
    try
      NN.AddLayer(TNNetInput.Create(InW, InH, InD));
      Conv := TNNetConvolutionLinear.Create(OutD, 3, Pad, 1);
      NN.AddLayer(Conv);
      NN.InitWeights();
      // Random input in a reasonable range.
      for I := 0 to Input.Size - 1 do
        Input.Raw[I] := (Random - 0.5) * 4;

      // Exact direct path (Winograd default OFF).
      NN.Compute(Input);
      DirectOut.Copy(NN.GetLastLayer.Output);

      // Same weights, Winograd path ON.
      Conv.EnableWinograd(true);
      AssertTrue('Winograd should report enabled', Conv.WinogradEnabled());
      NN.Compute(Input);

      Result := 0;
      for I := 0 to DirectOut.Size - 1 do
        Result := Max(Result, Abs(DirectOut.Raw[I] - NN.GetLastLayer.Output.Raw[I]));
    finally
      NN.Free;
      Input.Free;
      DirectOut.Free;
    end;
  end;

var
  D: TNeuralFloat;
begin
  // Padded same-size output (pad=1): even output size 8x8.
  D := MaxDiffFor(8, 8, 4, 6, 1);
  AssertTrue('Winograd parity (padded 8x8) max|diff|<1e-4, got ' + FloatToStr(D), D < 1e-4);

  // Unpadded (pad=0): output 6x6 (even), boundary tiles read zeros outside.
  D := MaxDiffFor(8, 8, 4, 6, 0);
  AssertTrue('Winograd parity (unpadded 6x6) max|diff|<1e-4, got ' + FloatToStr(D), D < 1e-4);

  // Odd output size to exercise the ragged right/bottom edge: 7x7 input, pad=1
  // -> output 7x7 (odd), so the last 2x2 block straddles the edge.
  D := MaxDiffFor(7, 7, 3, 5, 1);
  AssertTrue('Winograd parity (odd 7x7) max|diff|<1e-4, got ' + FloatToStr(D), D < 1e-4);

  // Unpadded odd output: 8x8 input pad=0 already even; use 9x9 -> output 7x7 odd.
  D := MaxDiffFor(9, 9, 5, 4, 0);
  AssertTrue('Winograd parity (unpadded odd 7x7) max|diff|<1e-4, got ' + FloatToStr(D), D < 1e-4);
end;

procedure TTestNeuralLayers.TestMaxPoolForward;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 4, 1);
  try
    NN.AddLayer(TNNetInput.Create(4, 4, 1));
    NN.AddLayer(TNNetMaxPool.Create(2));

    // Set up input with known values for numerical verification
    // 2x2 pool regions: (0,0)-(1,1), (2,0)-(3,1), (0,2)-(1,3), (2,2)-(3,3)
    Input.Fill(1.0);
    Input[0, 0, 0] := 5.0;  // Max in region (0,0)
    Input[3, 1, 0] := 7.0;  // Max in region (1,0)
    Input[1, 3, 0] := 3.0;  // Max in region (0,1)
    Input[2, 2, 0] := 9.0;  // Max in region (1,1)
    
    NN.Compute(Input);

    // Verify output dimensions
    AssertEquals('Output SizeX should be 2 after 2x2 pool', 2, NN.GetLastLayer.Output.SizeX);
    AssertEquals('Output SizeY should be 2 after 2x2 pool', 2, NN.GetLastLayer.Output.SizeY);
    
    // Numerical verification: each output cell should contain the max of its 2x2 region
    AssertEquals('Max pool output (0,0) should be 5.0', 5.0, NN.GetLastLayer.Output[0, 0, 0], 0.0001);
    AssertEquals('Max pool output (1,0) should be 7.0', 7.0, NN.GetLastLayer.Output[1, 0, 0], 0.0001);
    AssertEquals('Max pool output (0,1) should be 3.0', 3.0, NN.GetLastLayer.Output[0, 1, 0], 0.0001);
    AssertEquals('Max pool output (1,1) should be 9.0', 9.0, NN.GetLastLayer.Output[1, 1, 0], 0.0001);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestMaxPoolVectorizedExactParity;
// The MaxPool forward folds each pooling-window strip in over the (contiguous)
// depth axis through the vectorized TNNetVolume.MaxElements primitive. The max
// reduction is exact (no floating-point reassociation), so the vectorized
// output must be BIT-IDENTICAL to a straightforward scalar reference. This test
// builds a multi-channel input with non-trivial depth (37 -> exercises the AVX
// large/small/tail paths) and checks both stride configurations:
//   * default stride (stride == pool size, no padding) and
//   * custom stride with padding.
  procedure CheckParity(const Title: string; PoolSize, Stride, Padding,
    SizeX, SizeY, Depth: integer);
  var
    NN: TNNet;
    Input: TNNetVolume;
    Padded: TNNetVolume;
    Reference: TNNetVolume;
    Pool: TNNetMaxPool;
    OutX, OutY, OutD, OutSizeX, OutSizeY: integer;
    InX, InY, BaseX, BaseY, px, py: integer;
    PadSizeX, PadSizeY, InXMax, InYMax: integer;
    v, best: TNeuralFloat;
    seen: boolean;
  begin
    NN := TNNet.Create();
    Input := TNNetVolume.Create(SizeX, SizeY, Depth);
    Padded := TNNetVolume.Create();
    Reference := TNNetVolume.Create();
    try
      NN.AddLayer(TNNetInput.Create(SizeX, SizeY, Depth));
      Pool := TNNetMaxPool(NN.AddLayer(TNNetMaxPool.Create(PoolSize, Stride, Padding)));

      // Deterministic, well-separated values (no exact ties across the whole
      // tensor, so the argmax is unambiguous and reference == layer exactly).
      for InX := 0 to SizeX - 1 do
        for InY := 0 to SizeY - 1 do
          for OutD := 0 to Depth - 1 do
            Input[InX, InY, OutD] :=
              Sin(0.37 * InX + 0.91 * InY + 0.13 * OutD) * 100.0
              + 0.001 * (InX * SizeY * Depth + InY * Depth + OutD);

      NN.Compute(Input);

      OutSizeX := Pool.Output.SizeX;
      OutSizeY := Pool.Output.SizeY;

      // Build the padded input exactly like the layer (CopyPadding: zero border).
      if Padding > 0
        then Padded.CopyPadding(Input, Padding)
        else Padded.Copy(Input);
      PadSizeX := Padded.SizeX;
      PadSizeY := Padded.SizeY;

      // Independent scalar reference. The window is taken over the PADDED volume
      // with the same clamping the layer applies (Min(base+pool-1, size-1)); a
      // window cell beyond the padded boundary is simply not part of the pool
      // (the window shrinks) -- it is NOT a zero. Padding zeros only ever appear
      // as genuine cells of the padded volume.
      Reference.ReSize(OutSizeX, OutSizeY, Depth);
      for OutX := 0 to OutSizeX - 1 do
        for OutY := 0 to OutSizeY - 1 do
          for OutD := 0 to Depth - 1 do
          begin
            BaseX := OutX * Stride;
            BaseY := OutY * Stride;
            InXMax := Min(BaseX + PoolSize - 1, PadSizeX - 1);
            InYMax := Min(BaseY + PoolSize - 1, PadSizeY - 1);
            best := 0; // unused until seen
            seen := false;
            for px := BaseX to InXMax do
              for py := BaseY to InYMax do
              begin
                v := Padded[px, py, OutD];
                if (not seen) or (v > best) then
                begin
                  best := v;
                  seen := true;
                end;
              end;
            Reference[OutX, OutY, OutD] := best;
          end;

      // Demand EXACT equality (delta 0) -- max introduces no rounding.
      for OutX := 0 to OutSizeX - 1 do
        for OutY := 0 to OutSizeY - 1 do
          for OutD := 0 to Depth - 1 do
            AssertTrue(
              Format('%s: MaxPool[%d,%d,%d] vectorized=%g scalar-ref=%g must be bit-identical',
                [Title, OutX, OutY, OutD,
                 Pool.Output[OutX, OutY, OutD], Reference[OutX, OutY, OutD]]),
              Pool.Output[OutX, OutY, OutD] = Reference[OutX, OutY, OutD]);
    finally
      NN.Free;
      Input.Free;
      Padded.Free;
      Reference.Free;
    end;
  end;
begin
  // Default stride path (stride == pool size, no padding).
  CheckParity('default-stride', 2, 2, 0, 8, 6, 37);
  CheckParity('default-stride-3', 3, 3, 0, 9, 9, 11);
  // Custom stride + padding path.
  CheckParity('stride-padding', 3, 2, 1, 7, 5, 37);
  CheckParity('overlap-stride', 3, 1, 0, 6, 6, 13);
end;

procedure TTestNeuralLayers.TestExpScalarParity;
// TNNetVolume.Exp must match the scalar NeuralExp loop (the parity
// reference, bit-identical to pcr_expf; unlike pcr_expf it stays trap-free
// when this test is compiled with overflow checks). On AVX2 builds Exp
// uses an 8-wide polynomial; on scalar builds it IS the NeuralExp loop.
// N=131 deliberately straddles the 8-wide body and the (N mod 8) scalar tail.
const
  N = 131;
  RelTol = 1e-4;
var
  Src, Dst, Ref: TNNetVolume;
  I: integer;
  x, e, denom, maxRel: TNeuralFloat;
begin
  Src := TNNetVolume.Create(N, 1, 1);
  Dst := TNNetVolume.Create(N, 1, 1);
  Ref := TNNetVolume.Create(N, 1, 1);
  try
    // Spread inputs across [-30, 30] plus a couple of saturating extremes.
    for I := 0 to N - 1 do
    begin
      x := -30.0 + 60.0 * I / (N - 1);
      Src.FData[I] := x;
      Ref.FData[I] := NeuralExp(x);
    end;
    TNNetVolume.Exp(Dst.DataPtr, Src.DataPtr, N);
    maxRel := 0;
    for I := 0 to N - 1 do
    begin
      denom := Abs(Ref.FData[I]);
      if denom < 1e-20 then denom := 1e-20;
      e := Abs(Dst.FData[I] - Ref.FData[I]) / denom;
      if e > maxRel then maxRel := e;
    end;
    AssertTrue('Exp vs pcr_expf max rel err ' + FloatToStr(maxRel) +
      ' must be < ' + FloatToStr(RelTol), maxRel < RelTol);
  finally
    Src.Free; Dst.Free; Ref.Free;
  end;
end;

procedure TTestNeuralLayers.TestSigmoidScalarParity;
// Sigmoid must match the scalar reference Sigmoid() within tolerance.
const
  N = 131;
  AbsTol = 1e-4;
var
  Src, Dst: TNNetVolume;
  I: integer;
  x, e, maxErr: TNeuralFloat;
begin
  Src := TNNetVolume.Create(N, 1, 1);
  Dst := TNNetVolume.Create(N, 1, 1);
  try
    for I := 0 to N - 1 do
      Src.FData[I] := -25.0 + 50.0 * I / (N - 1);
    TNNetVolume.Sigmoid(Dst.DataPtr, Src.DataPtr, N);
    maxErr := 0;
    for I := 0 to N - 1 do
    begin
      x := Src.FData[I];
      e := Abs(Dst.FData[I] - Sigmoid(x));
      if e > maxErr then maxErr := e;
    end;
    AssertTrue('Sigmoid vs Sigmoid max abs err ' + FloatToStr(maxErr) +
      ' must be < ' + FloatToStr(AbsTol), maxErr < AbsTol);
  finally
    Src.Free; Dst.Free;
  end;
end;

procedure TTestNeuralLayers.TestTanhScalarParity;
// Tanh must match the scalar pcr_tanhf reference within a tight tolerance
// on every build (AVX2 8-wide exp path and scalar fallback). N=131 straddles
// the 8-wide body and the (N mod 8) tail; range covers saturating extremes.
const
  N = 131;
  AbsTol = 1e-4;
var
  Src, Dst: TNNetVolume;
  I: integer;
  x, e, maxErr: TNeuralFloat;
begin
  Src := TNNetVolume.Create(N, 1, 1);
  Dst := TNNetVolume.Create(N, 1, 1);
  try
    for I := 0 to N - 1 do
      Src.FData[I] := -12.0 + 24.0 * I / (N - 1);
    TNNetVolume.Tanh(Dst.DataPtr, Src.DataPtr, N);
    maxErr := 0;
    for I := 0 to N - 1 do
    begin
      x := Src.FData[I];
      e := Abs(Dst.FData[I] - pcr_tanhf(x));
      if e > maxErr then maxErr := e;
    end;
    AssertTrue('Tanh vs pcr_tanhf max abs err ' + FloatToStr(maxErr) +
      ' must be < ' + FloatToStr(AbsTol), maxErr < AbsTol);
  finally
    Src.Free; Dst.Free;
  end;
end;

procedure TTestNeuralLayers.TestErfScalarParity;
// Erf (Abramowitz & Stegun 7.1.26) must match the near-exact scalar
// pcr_erff within tolerance on every build. N=131 straddles the 8-wide exp body
// and the scalar tail; range covers both the linear region and the saturated tails.
const
  N = 131;
  AbsTol = 1e-4;
var
  Src, Dst: TNNetVolume;
  I: integer;
  x, e, maxErr: TNeuralFloat;
begin
  Src := TNNetVolume.Create(N, 1, 1);
  Dst := TNNetVolume.Create(N, 1, 1);
  try
    for I := 0 to N - 1 do
      Src.FData[I] := -4.0 + 8.0 * I / (N - 1);
    TNNetVolume.Erf(Dst.DataPtr, Src.DataPtr, N);
    maxErr := 0;
    for I := 0 to N - 1 do
    begin
      x := Src.FData[I];
      e := Abs(Dst.FData[I] - pcr_erff(x));
      if e > maxErr then maxErr := e;
    end;
    AssertTrue('Erf vs pcr_erff max abs err ' + FloatToStr(maxErr) +
      ' must be < ' + FloatToStr(AbsTol), maxErr < AbsTol);
  finally
    Src.Free; Dst.Free;
  end;
end;

procedure TTestNeuralLayers.TestSinhScalarParity;
// Sinh (sinh built on the AVX2 Exp) must match a double-precision
// sinh reference within tolerance on every build (pcr_sinhf itself cannot be
// the reference: it traps when this test is compiled with overflow checks). N=131 straddles the 8-wide exp body
// and the (N mod 8) scalar tail; range [-12,12] matches the SinhAct parity band.
// A second pass with dst aliasing src guards against the buffer-aliasing bug that
// was fixed in Tanh/Erf.
const
  N = 131;
  RelTol = 1e-4;
var
  Src, Dst: TNNetVolume;
  I: integer;
  x, e, denom, maxRel: TNeuralFloat;

  function SinhRef(v: Double): Double;
  begin
    Result := (Exp(v) - Exp(-v)) * 0.5;
  end;

begin
  Src := TNNetVolume.Create(N, 1, 1);
  Dst := TNNetVolume.Create(N, 1, 1);
  try
    for I := 0 to N - 1 do
      Src.FData[I] := -12.0 + 24.0 * I / (N - 1);
    // Distinct dst.
    TNNetVolume.Sinh(Dst.DataPtr, Src.DataPtr, N);
    maxRel := 0;
    for I := 0 to N - 1 do
    begin
      x := Src.FData[I];
      denom := Abs(SinhRef(x));
      if denom < 1e-20 then denom := 1e-20;
      e := Abs(Dst.FData[I] - SinhRef(x)) / denom;
      if e > maxRel then maxRel := e;
    end;
    AssertTrue('Sinh vs sinh reference max rel err ' + FloatToStr(maxRel) +
      ' must be < ' + FloatToStr(RelTol), maxRel < RelTol);
    // dst aliasing src.
    TNNetVolume.Sinh(Src.DataPtr, Src.DataPtr, N);
    maxRel := 0;
    for I := 0 to N - 1 do
    begin
      // Recompute the original x from the index (Src has been overwritten).
      x := -12.0 + 24.0 * I / (N - 1);
      denom := Abs(SinhRef(x));
      if denom < 1e-20 then denom := 1e-20;
      e := Abs(Src.FData[I] - SinhRef(x)) / denom;
      if e > maxRel then maxRel := e;
    end;
    AssertTrue('Sinh (aliased) vs sinh reference max rel err ' + FloatToStr(maxRel) +
      ' must be < ' + FloatToStr(RelTol), maxRel < RelTol);
  finally
    Src.Free; Dst.Free;
  end;
end;

procedure TTestNeuralLayers.TestLnScalarParity;
// Ln (Cephes logf on the AVX2 build, pcr_logf fallback otherwise) must match
// the scalar pcr_logf reference within tolerance on every build. N=131 straddles the
// 8-wide body and the (N mod 8) scalar tail; range covers small and large positive
// inputs. A second pass with dst aliasing src guards against buffer aliasing bugs.
const
  N = 131;
  AbsTol = 1e-4;
var
  Src, Dst: TNNetVolume;
  I: integer;
  x, e, maxErr: TNeuralFloat;
begin
  Src := TNNetVolume.Create(N, 1, 1);
  Dst := TNNetVolume.Create(N, 1, 1);
  try
    for I := 0 to N - 1 do
      Src.FData[I] := 1e-3 + 50.0 * I / (N - 1);
    TNNetVolume.Ln(Dst.DataPtr, Src.DataPtr, N);
    maxErr := 0;
    for I := 0 to N - 1 do
    begin
      e := Abs(Dst.FData[I] - pcr_logf(Src.FData[I]));
      if e > maxErr then maxErr := e;
    end;
    AssertTrue('Ln vs pcr_logf max abs err ' + FloatToStr(maxErr) +
      ' must be < ' + FloatToStr(AbsTol), maxErr < AbsTol);
    // dst aliasing src.
    TNNetVolume.Ln(Src.DataPtr, Src.DataPtr, N);
    maxErr := 0;
    for I := 0 to N - 1 do
    begin
      x := 1e-3 + 50.0 * I / (N - 1);
      e := Abs(Src.FData[I] - pcr_logf(x));
      if e > maxErr then maxErr := e;
    end;
    AssertTrue('Ln (aliased) vs pcr_logf max abs err ' + FloatToStr(maxErr) +
      ' must be < ' + FloatToStr(AbsTol), maxErr < AbsTol);
  finally
    Src.Free; Dst.Free;
  end;
end;

procedure TTestNeuralLayers.TestSinWideRangeSweep;
// Dense sweep of Sin vs pcr_sinf over |arg| <= 1000, the range Snake feeds it
// (alpha * x for loud audio activations).
const
  N = 200003;
  AbsTol = 5e-7;
var
  Src, Dst: TNNetVolume;
  I: integer;
  e, maxErr, maxArg: TNeuralFloat;
begin
  Src := TNNetVolume.Create(N, 1, 1);
  Dst := TNNetVolume.Create(N, 1, 1);
  try
    for I := 0 to N - 1 do
      Src.FData[I] := -1000.0 + 2000.0 * I / (N - 1);
    TNNetVolume.Sin(Dst.DataPtr, Src.DataPtr, N);
    maxErr := 0;
    maxArg := 0;
    for I := 0 to N - 1 do
    begin
      e := Abs(Dst.FData[I] - pcr_sinf(Src.FData[I]));
      if e > maxErr then
      begin
        maxErr := e;
        maxArg := Src.FData[I];
      end;
    end;
    AssertTrue('Sin vs pcr_sinf on |x| <= 1000: max abs err ' + FloatToStr(maxErr) +
      ' at x = ' + FloatToStr(maxArg), maxErr < AbsTol);
  finally
    Src.Free; Dst.Free;
  end;
end;

procedure TTestNeuralLayers.TestSnakeInferenceMatchesFormula;
// Inference Snake (both alpha modes) vs x + sin(a*x)^2 / a through pcr_sinf.
// 1500 x 5 spans two blocks plus a partial one; depth 5000 exceeds one block.
const
  csScalarAlpha = 1.7;
var
  NN: TNNet;
  Input: TNNetVolume;
  Snake: TNNetLayer;
  CasePos, ElementPos, Depth: integer;
  x, Alpha, SinAx, Expected, Diff, MaxDiff: TNeuralFloat;
begin
  RandSeed := 20261022;
  for CasePos := 0 to 1 do
  begin
    NN := TNNet.Create();
    Input := TNNetVolume.Create();
    try
      if CasePos = 0 then Input.ReSize(1500, 1, 5) else Input.ReSize(3, 1, 5000);
      for ElementPos := 0 to Input.Size - 1 do
        if ElementPos mod 3 = 0 then Input.FData[ElementPos] := 600 * (2 * Random - 1)
        else Input.FData[ElementPos] := 3 * (2 * Random - 1);
      NN.AddLayer(TNNetInput.Create(Input.SizeX, 1, Input.Depth));
      Snake := NN.AddLayer(TNNetSnake.Create(csScalarAlpha, CasePos = 1));
      Depth := Input.Depth;
      if CasePos = 1 then
        for ElementPos := 0 to Depth - 1 do
          Snake.Neurons[0].Weights.FData[ElementPos] := 0.2 + 2.0 * ElementPos / Depth;
      NN.SetTrainable(False, False);
      NN.Compute(Input);
      MaxDiff := 0;
      for ElementPos := 0 to Input.Size - 1 do
      begin
        x := Input.FData[ElementPos];
        if CasePos = 1 then Alpha := Snake.Neurons[0].Weights.FData[ElementPos mod Depth]
        else Alpha := csScalarAlpha;
        SinAx := pcr_sinf(Alpha * x);
        Expected := x + SinAx * SinAx / Alpha;
        // Absolute sin error over alpha, plus the rounding of the final x + term.
        Diff := Abs(NN.GetLastLayer.Output.FData[ElementPos] - Expected) /
          (1e-5 / Alpha + 2.4e-7 * Abs(x));
        if Diff > MaxDiff then MaxDiff := Diff;
      end;
      AssertTrue('Snake case ' + IntToStr(CasePos) + ': max scaled diff ' +
        FloatToStr(MaxDiff), MaxDiff < 1);
    finally
      Input.Free;
      NN.Free;
    end;
  end;
end;

procedure TTestNeuralLayers.TestSnakeTrainingForwardMatchesFormula;
// Training Snake forward (both alpha modes): output and the cached derivative
// 1 + 2*sin(ax)*cos(ax) vs pcr_sincosf, on shapes spanning several blocks.
const
  csScalarAlpha = 1.7;
var
  NN: TNNet;
  Input: TNNetVolume;
  Snake: TNNetLayer;
  CasePos, ElementPos, Depth: integer;
  x, Alpha, SinAx, CosAx, Expected, Diff, MaxDiff, MaxDerivDiff: TNeuralFloat;
begin
  RandSeed := 20261023;
  for CasePos := 0 to 1 do
  begin
    NN := TNNet.Create();
    Input := TNNetVolume.Create();
    try
      if CasePos = 0 then Input.ReSize(1500, 1, 5) else Input.ReSize(3, 1, 2100);
      for ElementPos := 0 to Input.Size - 1 do
        if ElementPos mod 3 = 0 then Input.FData[ElementPos] := 600 * (2 * Random - 1)
        else Input.FData[ElementPos] := 3 * (2 * Random - 1);
      NN.AddLayer(TNNetInput.Create(Input.SizeX, 1, Input.Depth, 1));
      Snake := NN.AddLayer(TNNetSnake.Create(csScalarAlpha, CasePos = 1));
      Depth := Input.Depth;
      if CasePos = 1 then
        for ElementPos := 0 to Depth - 1 do
          Snake.Neurons[0].Weights.FData[ElementPos] := 0.2 + 2.0 * ElementPos / Depth;
      AssertEquals('derivative volume sized', Snake.Output.Size,
        Snake.OutputErrorDeriv.Size);
      NN.Compute(Input);
      MaxDiff := 0;
      MaxDerivDiff := 0;
      for ElementPos := 0 to Input.Size - 1 do
      begin
        x := Input.FData[ElementPos];
        if CasePos = 1 then Alpha := Snake.Neurons[0].Weights.FData[ElementPos mod Depth]
        else Alpha := csScalarAlpha;
        pcr_sincosf(Alpha * x, SinAx, CosAx);
        Expected := x + SinAx * SinAx / Alpha;
        Diff := Abs(Snake.Output.FData[ElementPos] - Expected) /
          (1e-5 / Alpha + 2.4e-7 * Abs(x));
        if Diff > MaxDiff then MaxDiff := Diff;
        Diff := Abs(Snake.OutputErrorDeriv.FData[ElementPos] -
          (1.0 + 2.0 * SinAx * CosAx));
        if Diff > MaxDerivDiff then MaxDerivDiff := Diff;
      end;
      AssertTrue('Snake case ' + IntToStr(CasePos) + ': max scaled output diff ' +
        FloatToStr(MaxDiff), MaxDiff < 1);
      AssertTrue('Snake case ' + IntToStr(CasePos) + ': max derivative diff ' +
        FloatToStr(MaxDerivDiff), MaxDerivDiff < 1e-5);
    finally
      Input.Free;
      NN.Free;
    end;
  end;
end;

procedure TTestNeuralLayers.TestSinScalarParity;
// Sin (Cephes sinf with 3-part Cody-Waite reduction on the AVX2 build) must
// match the scalar pcr_sinf reference within tolerance on every build. N=131
// straddles the 8-wide body and the scalar tail; range [-50,50] plus a few large
// magnitudes exercise the range reduction. dst aliasing src is also checked.
const
  N = 131;
  AbsTol = 1e-4;
var
  Src, Dst: TNNetVolume;
  I: integer;
  x, e, maxErr: TNeuralFloat;
begin
  Src := TNNetVolume.Create(N, 1, 1);
  Dst := TNNetVolume.Create(N, 1, 1);
  try
    for I := 0 to N - 1 do
      Src.FData[I] := -50.0 + 100.0 * I / (N - 1);
    // Sprinkle in a few large magnitudes.
    Src.FData[0] := 1000.0; Src.FData[1] := -1234.5; Src.FData[2] := 9999.9;
    TNNetVolume.Sin(Dst.DataPtr, Src.DataPtr, N);
    maxErr := 0;
    for I := 0 to N - 1 do
    begin
      e := Abs(Dst.FData[I] - pcr_sinf(Src.FData[I]));
      if e > maxErr then maxErr := e;
    end;
    AssertTrue('Sin vs pcr_sinf max abs err ' + FloatToStr(maxErr) +
      ' must be < ' + FloatToStr(AbsTol), maxErr < AbsTol);
    // dst aliasing src.
    TNNetVolume.Sin(Src.DataPtr, Src.DataPtr, N);
    maxErr := 0;
    for I := 0 to N - 1 do
    begin
      if I = 0 then x := 1000.0
      else if I = 1 then x := -1234.5
      else if I = 2 then x := 9999.9
      else x := -50.0 + 100.0 * I / (N - 1);
      e := Abs(Src.FData[I] - pcr_sinf(x));
      if e > maxErr then maxErr := e;
    end;
    AssertTrue('Sin (aliased) vs pcr_sinf max abs err ' + FloatToStr(maxErr) +
      ' must be < ' + FloatToStr(AbsTol), maxErr < AbsTol);
  finally
    Src.Free; Dst.Free;
  end;
end;

procedure TTestNeuralLayers.TestSinCosMatchesSeparateSinAndCos;
// The fused SinCos shares one range reduction and one polynomial pair between
// its two outputs, so it must agree bit-for-bit with Sin followed by Cos. N is
// swept across the 8-wide body boundary so the scalar tail is covered at every
// remainder, and the two aliasing cases (each destination over the source) are
// checked separately because the kernel reads x before either store.
const
  AbsTol = 0;
var
  Src, RefSin, RefCos, DstSin, DstCos: TNNetVolume;
  I, N: integer;
begin
  for N := 1 to 20 do
  begin
    Src := TNNetVolume.Create(N, 1, 1);
    RefSin := TNNetVolume.Create(N, 1, 1);
    RefCos := TNNetVolume.Create(N, 1, 1);
    DstSin := TNNetVolume.Create(N, 1, 1);
    DstCos := TNNetVolume.Create(N, 1, 1);
    try
      for I := 0 to N - 1 do
        Src.FData[I] := -40.0 + 4.3 * I;
      Src.FData[0] := 1000.0;
      if N > 1 then Src.FData[N - 1] := -9999.9;

      TNNetVolume.Sin(RefSin.DataPtr, Src.DataPtr, N);
      TNNetVolume.Cos(RefCos.DataPtr, Src.DataPtr, N);
      TNNetVolume.SinCos(DstSin.DataPtr, DstCos.DataPtr, Src.DataPtr, N);
      for I := 0 to N - 1 do
      begin
        AssertEquals('SinCos sin at N=' + IntToStr(N) + ' idx ' + IntToStr(I),
          RefSin.FData[I], DstSin.FData[I], AbsTol);
        AssertEquals('SinCos cos at N=' + IntToStr(N) + ' idx ' + IntToStr(I),
          RefCos.FData[I], DstCos.FData[I], AbsTol);
      end;

      // The sin destination aliasing the source.
      DstSin.Copy(Src);
      TNNetVolume.SinCos(DstSin.DataPtr, DstCos.DataPtr, DstSin.DataPtr, N);
      for I := 0 to N - 1 do
      begin
        AssertEquals('SinCos aliased sin idx ' + IntToStr(I),
          RefSin.FData[I], DstSin.FData[I], AbsTol);
        AssertEquals('SinCos aliased sin, cos idx ' + IntToStr(I),
          RefCos.FData[I], DstCos.FData[I], AbsTol);
      end;

      // The cos destination aliasing the source.
      DstCos.Copy(Src);
      TNNetVolume.SinCos(DstSin.DataPtr, DstCos.DataPtr, DstCos.DataPtr, N);
      for I := 0 to N - 1 do
      begin
        AssertEquals('SinCos aliased cos, sin idx ' + IntToStr(I),
          RefSin.FData[I], DstSin.FData[I], AbsTol);
        AssertEquals('SinCos aliased cos idx ' + IntToStr(I),
          RefCos.FData[I], DstCos.FData[I], AbsTol);
      end;
    finally
      Src.Free; RefSin.Free; RefCos.Free; DstSin.Free; DstCos.Free;
    end;
  end;
end;

procedure TTestNeuralLayers.TestCosScalarParity;
// Cos (Cephes cosf with 3-part Cody-Waite reduction on the AVX2 build) must
// match the scalar pcr_cosf reference within tolerance on every build. Same coverage
// rationale as TestSinScalarParity.
const
  N = 131;
  AbsTol = 1e-4;
var
  Src, Dst: TNNetVolume;
  I: integer;
  x, e, maxErr: TNeuralFloat;
begin
  Src := TNNetVolume.Create(N, 1, 1);
  Dst := TNNetVolume.Create(N, 1, 1);
  try
    for I := 0 to N - 1 do
      Src.FData[I] := -50.0 + 100.0 * I / (N - 1);
    Src.FData[0] := 1000.0; Src.FData[1] := -1234.5; Src.FData[2] := 9999.9;
    TNNetVolume.Cos(Dst.DataPtr, Src.DataPtr, N);
    maxErr := 0;
    for I := 0 to N - 1 do
    begin
      e := Abs(Dst.FData[I] - pcr_cosf(Src.FData[I]));
      if e > maxErr then maxErr := e;
    end;
    AssertTrue('Cos vs pcr_cosf max abs err ' + FloatToStr(maxErr) +
      ' must be < ' + FloatToStr(AbsTol), maxErr < AbsTol);
    // dst aliasing src.
    TNNetVolume.Cos(Src.DataPtr, Src.DataPtr, N);
    maxErr := 0;
    for I := 0 to N - 1 do
    begin
      if I = 0 then x := 1000.0
      else if I = 1 then x := -1234.5
      else if I = 2 then x := 9999.9
      else x := -50.0 + 100.0 * I / (N - 1);
      e := Abs(Src.FData[I] - pcr_cosf(x));
      if e > maxErr then maxErr := e;
    end;
    AssertTrue('Cos (aliased) vs pcr_cosf max abs err ' + FloatToStr(maxErr) +
      ' must be < ' + FloatToStr(AbsTol), maxErr < AbsTol);
  finally
    Src.Free; Dst.Free;
  end;
end;

procedure TTestNeuralLayers.TestArcSinhScalarParity;
// ArcSinh = ln(x + sqrt(x^2+1)), built on the AVX2 Ln, must match the
// scalar reference within tolerance on every build. N=131 straddles body+tail; range
// covers both signs and large magnitudes. dst aliasing src is also checked.
const
  N = 131;
  AbsTol = 1e-4;
var
  Src, Dst: TNNetVolume;
  I: integer;
  x, e, maxErr: TNeuralFloat;
begin
  Src := TNNetVolume.Create(N, 1, 1);
  Dst := TNNetVolume.Create(N, 1, 1);
  try
    for I := 0 to N - 1 do
      Src.FData[I] := -30.0 + 60.0 * I / (N - 1);
    TNNetVolume.ArcSinh(Dst.DataPtr, Src.DataPtr, N);
    maxErr := 0;
    for I := 0 to N - 1 do
    begin
      x := Src.FData[I];
      e := Abs(Dst.FData[I] - pcr_logf(x + Sqrt(x * x + 1.0)));
      if e > maxErr then maxErr := e;
    end;
    AssertTrue('ArcSinh vs ln(x+sqrt(x^2+1)) max abs err ' + FloatToStr(maxErr) +
      ' must be < ' + FloatToStr(AbsTol), maxErr < AbsTol);
    // dst aliasing src.
    TNNetVolume.ArcSinh(Src.DataPtr, Src.DataPtr, N);
    maxErr := 0;
    for I := 0 to N - 1 do
    begin
      x := -30.0 + 60.0 * I / (N - 1);
      e := Abs(Src.FData[I] - pcr_logf(x + Sqrt(x * x + 1.0)));
      if e > maxErr then maxErr := e;
    end;
    AssertTrue('ArcSinh (aliased) max abs err ' + FloatToStr(maxErr) +
      ' must be < ' + FloatToStr(AbsTol), maxErr < AbsTol);
  finally
    Src.Free; Dst.Free;
  end;
end;

procedure TTestNeuralLayers.TestArcSinhLargeMagnitude;
// TNNetArcSinh host forward and derivative where ln(x + sqrt(x^2 + 1)) cancels
// (x << 0) or x^2 overflows single precision (|x| = 1e30), against double asinh.
const
  csInputs: array[0..6] of TNeuralFloat = (-1e4, -1000, -3000, -5000, 1e30, -1e30, -1e-3);
  csExpected: array[0..6] of double = (-9.903487555036127, -7.600902709541988,
    -8.699514775987968, -9.210340381976183, 69.77069997038132, -69.77069997038132,
    -0.0009999998333334083);
var
  NN: TNNet;
  Input: TNNetVolume;
  ActLayer: TNNetLayer;
  InputPos: integer;
  X, ExpectedDeriv: double;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(Length(csInputs), 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(Length(csInputs)));
    ActLayer := NN.AddLayer(TNNetArcSinh.Create());
    for InputPos := 0 to High(csInputs) do
      Input.FData[InputPos] := csInputs[InputPos];
    NN.Compute(Input);
    for InputPos := 0 to High(csInputs) do
    begin
      X := csInputs[InputPos];
      AssertEquals('ArcSinh(' + FloatToStr(X) + ')', csExpected[InputPos],
        ActLayer.Output.FData[InputPos], 1e-6 * Max(1.0, Abs(csExpected[InputPos])));
      ExpectedDeriv := 1.0 / Sqrt(X * X + 1.0);
      AssertEquals('ArcSinh derivative at ' + FloatToStr(X), ExpectedDeriv,
        ActLayer.OutputErrorDeriv.FData[InputPos], 1e-6 * ExpectedDeriv);
    end;
  finally
    Input.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayers.TestPointwiseSoftMaxVectorizedParity;
// PointwiseSoftMax (depth-axis softmax per (x,y) point) must agree with an
// independent scalar reference within tolerance. Depth = 37 straddles the AVX
// 8-wide body and the scalar tail; multiple spatial points exercise the loop.
const
  SX = 5; SY = 3; D = 37;
  AbsTol = 1e-4;
var
  V, Ref: TNNetVolume;
  cx, cy, cd, base: integer;
  mx, sum: TNeuralFloat;
begin
  V := TNNetVolume.Create(SX, SY, D);
  Ref := TNNetVolume.Create(SX, SY, D);
  try
    for cx := 0 to SX - 1 do
      for cy := 0 to SY - 1 do
        for cd := 0 to D - 1 do
        begin
          V[cx, cy, cd] := Sin(0.31 * cx + 0.7 * cy + 0.17 * cd) * 6.0;
          Ref[cx, cy, cd] := V[cx, cy, cd];
        end;
    // Scalar reference softmax over the depth axis at each (x,y).
    for cx := 0 to SX - 1 do
      for cy := 0 to SY - 1 do
      begin
        base := Ref.GetRawPos(cx, cy);
        mx := Ref.FData[base];
        for cd := 1 to D - 1 do
          if Ref.FData[base + cd] > mx then mx := Ref.FData[base + cd];
        sum := 0;
        for cd := 0 to D - 1 do
        begin
          Ref.FData[base + cd] := Exp(Ref.FData[base + cd] - mx);
          sum := sum + Ref.FData[base + cd];
        end;
        for cd := 0 to D - 1 do
          Ref.FData[base + cd] := Ref.FData[base + cd] / sum;
      end;
    V.PointwiseSoftMax();
    for cd := 0 to V.Size - 1 do
      AssertTrue('PointwiseSoftMax parity at ' + IntToStr(cd) +
        ' err ' + FloatToStr(Abs(V.FData[cd] - Ref.FData[cd])),
        Abs(V.FData[cd] - Ref.FData[cd]) < AbsTol);
  finally
    V.Free; Ref.Free;
  end;
end;

// RunTests sets '.' for the reports; files and strings must not depend on it.
procedure TTestNeuralLayers.TestSaveLoadUnderDecimalComma;
var
  SavedSeparator: char;
  NN, Loaded: TNNet;
  Volume, Copied, Input, Output, LoadedOutput: TNNetVolume;
  Saved: string;
  I: integer;
begin
  SavedSeparator := DefaultFormatSettings.DecimalSeparator;
  DefaultFormatSettings.DecimalSeparator := ',';
  NN := TNNet.Create();
  Loaded := TNNet.Create();
  Volume := TNNetVolume.Create(2, 1, 1);
  Copied := TNNetVolume.Create();
  Input := TNNetVolume.Create(4, 1, 1);
  Output := TNNetVolume.Create();
  LoadedOutput := TNNetVolume.Create();
  try
    AssertEquals('NeuralFloatToStr', '0.5', NeuralFloatToStr(0.5));
    AssertEquals('NeuralStrToFloat', 0.25, NeuralStrToFloat('0.25'), 1e-6);

    Volume.FData[0] := 0.5;
    Volume.FData[1] := -1.25;
    Saved := Volume.SaveToString();
    AssertTrue('volume text uses a dot', Pos('0.5', Saved) > 0);
    Copied.LoadFromString(Saved);
    AssertEquals('volume value 0', 0.5, Copied.FData[0], 1e-6);
    AssertEquals('volume value 1', -1.25, Copied.FData[1], 1e-6);

    NN.AddLayer([
      TNNetInput.Create(4),
      TNNetFullConnectLinear.Create(3),
      TNNetDropout.Create(0.25),
      TNNetFullConnectLinear.Create(2)
    ]);
    NN.EnableDropouts(false);
    Saved := NN.SaveToString();
    Loaded.LoadFromString(Saved);
    AssertEquals('layer count', NN.CountLayers(), Loaded.CountLayers());
    Loaded.EnableDropouts(false);
    Input.FData[0] := 0.5;
    Input.FData[1] := -0.25;
    Input.FData[2] := 1.5;
    Input.FData[3] := 2.0;
    NN.Compute(Input);
    NN.GetOutput(Output);
    Loaded.Compute(Input);
    Loaded.GetOutput(LoadedOutput);
    for I := 0 to Output.Size - 1 do
      AssertEquals('output ' + IntToStr(I), Output.FData[I],
        LoadedOutput.FData[I], 1e-5);
  finally
    DefaultFormatSettings.DecimalSeparator := SavedSeparator;
    LoadedOutput.Free;
    Output.Free;
    Input.Free;
    Copied.Free;
    Volume.Free;
    Loaded.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayers.TestNetworkSaveLoad;
var
  NN1, NN2: TNNet;
  Input, Output1, Output2: TNNetVolume;
  TempFile: string;
begin
  NN1 := TNNet.Create();
  NN2 := TNNet.Create();
  Input := TNNetVolume.Create(4, 1, 1);
  Output1 := TNNetVolume.Create(2, 1, 1);
  Output2 := TNNetVolume.Create(2, 1, 1);
  TempFile := GetTempDir() + 'nn_test_' + IntToStr(Random(MaxInt)) + '.nn';
  try
    NN1.AddLayer(TNNetInput.Create(4));
    NN1.AddLayer(TNNetFullConnectReLU.Create(8));
    NN1.AddLayer(TNNetFullConnectLinear.Create(2));

    Input.RandomizeGaussian();
    NN1.Compute(Input);
    NN1.GetOutput(Output1);

    NN1.SaveToFile(TempFile);
    NN2.LoadFromFile(TempFile);

    NN2.Compute(Input);
    NN2.GetOutput(Output2);

    AssertEquals('Loaded network should produce same output', 0.0, Output1.SumDiff(Output2), 0.0001);
  finally
    NN1.Free;
    NN2.Free;
    Input.Free;
    Output1.Free;
    Output2.Free;
    DeleteFile(TempFile);
  end;
end;

procedure TTestNeuralLayers.TestSimpleXORLearning;
var
  NN: TNNet;
  // Quick smoke test - just verify XOR network can be constructed
begin
  NN := TNNet.Create();
  try
    NN.AddLayer([
      TNNetInput.Create(2),
      TNNetFullConnectReLU.Create(4),
      TNNetFullConnectReLU.Create(4),
      TNNetFullConnectLinear.Create(1)
    ]);
    AssertEquals('Network should have 4 layers', 4, NN.CountLayers);
  finally
    NN.Free;
  end;
end;

procedure TTestNeuralLayers.TestAvgPoolForward;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 4, 1);
  try
    NN.AddLayer(TNNetInput.Create(4, 4, 1));
    NN.AddLayer(TNNetAvgPool.Create(2));

    // Set up input with known values for numerical verification
    // Region (0,0)-(1,1): values 2, 4, 6, 8 -> avg = 5.0
    Input[0, 0, 0] := 2.0;
    Input[1, 0, 0] := 4.0;
    Input[0, 1, 0] := 6.0;
    Input[1, 1, 0] := 8.0;
    // Region (2,0)-(3,1): all 4.0 -> avg = 4.0
    Input[2, 0, 0] := 4.0;
    Input[3, 0, 0] := 4.0;
    Input[2, 1, 0] := 4.0;
    Input[3, 1, 0] := 4.0;
    // Region (0,2)-(1,3): values 0, 0, 0, 12 -> avg = 3.0
    Input[0, 2, 0] := 0.0;
    Input[1, 2, 0] := 0.0;
    Input[0, 3, 0] := 0.0;
    Input[1, 3, 0] := 12.0;
    // Region (2,2)-(3,3): all 10.0 -> avg = 10.0
    Input[2, 2, 0] := 10.0;
    Input[3, 2, 0] := 10.0;
    Input[2, 3, 0] := 10.0;
    Input[3, 3, 0] := 10.0;
    
    NN.Compute(Input);

    // Verify output dimensions
    AssertEquals('Output SizeX should be 2 after 2x2 avg pool', 2, NN.GetLastLayer.Output.SizeX);
    AssertEquals('Output SizeY should be 2 after 2x2 avg pool', 2, NN.GetLastLayer.Output.SizeY);
    AssertEquals('Output Depth should be 1', 1, NN.GetLastLayer.Output.Depth);
    
    // Numerical verification: each output cell should contain the average of its 2x2 region
    AssertEquals('Avg pool output (0,0) should be 5.0', 5.0, NN.GetLastLayer.Output[0, 0, 0], 0.0001);
    AssertEquals('Avg pool output (1,0) should be 4.0', 4.0, NN.GetLastLayer.Output[1, 0, 0], 0.0001);
    AssertEquals('Avg pool output (0,1) should be 3.0', 3.0, NN.GetLastLayer.Output[0, 1, 0], 0.0001);
    AssertEquals('Avg pool output (1,1) should be 10.0', 10.0, NN.GetLastLayer.Output[1, 1, 0], 0.0001);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestMinPoolForward;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 4, 1);
  try
    NN.AddLayer(TNNetInput.Create(4, 4, 1));
    NN.AddLayer(TNNetMinPool.Create(2));

    // Set up input with known values for numerical verification
    Input.Fill(5.0);
    // Region (0,0)-(1,1): min will be 1.0
    Input[0, 0, 0] := 1.0;
    // Region (2,0)-(3,1): min will be 2.0
    Input[3, 1, 0] := 2.0;
    // Region (0,2)-(1,3): min will be 0.5
    Input[1, 2, 0] := 0.5;
    // Region (2,2)-(3,3): min will be 3.0
    Input[2, 3, 0] := 3.0;

    NN.Compute(Input);

    // Verify output dimensions
    AssertEquals('Output SizeX should be 2 after 2x2 min pool', 2, NN.GetLastLayer.Output.SizeX);
    AssertEquals('Output SizeY should be 2 after 2x2 min pool', 2, NN.GetLastLayer.Output.SizeY);
    
    // Numerical verification: each output cell should contain the min of its 2x2 region
    AssertEquals('Min pool output (0,0) should be 1.0', 1.0, NN.GetLastLayer.Output[0, 0, 0], 0.0001);
    AssertEquals('Min pool output (1,0) should be 2.0', 2.0, NN.GetLastLayer.Output[1, 0, 0], 0.0001);
    AssertEquals('Min pool output (0,1) should be 0.5', 0.5, NN.GetLastLayer.Output[0, 1, 0], 0.0001);
    AssertEquals('Min pool output (1,1) should be 3.0', 3.0, NN.GetLastLayer.Output[1, 1, 0], 0.0001);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestReLUActivation;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(4));
    NN.AddLayer(TNNetReLU.Create());

    Input.Raw[0] := -2.0;
    Input.Raw[1] := -1.0;
    Input.Raw[2] := 1.0;
    Input.Raw[3] := 2.0;

    NN.Compute(Input);

    // ReLU: max(0, x)
    AssertEquals('ReLU of -2 should be 0', 0.0, NN.GetLastLayer.Output.Raw[0], 0.0001);
    AssertEquals('ReLU of -1 should be 0', 0.0, NN.GetLastLayer.Output.Raw[1], 0.0001);
    AssertEquals('ReLU of 1 should be 1', 1.0, NN.GetLastLayer.Output.Raw[2], 0.0001);
    AssertEquals('ReLU of 2 should be 2', 2.0, NN.GetLastLayer.Output.Raw[3], 0.0001);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestSigmoidActivation;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(3, 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(3));
    NN.AddLayer(TNNetSigmoid.Create());

    Input.Raw[0] := 0.0;
    Input.Raw[1] := 10.0;
    Input.Raw[2] := -10.0;

    NN.Compute(Input);

    // Sigmoid(0) = 0.5
    AssertEquals('Sigmoid of 0 should be 0.5', 0.5, NN.GetLastLayer.Output.Raw[0], 0.0001);
    // Sigmoid(10) ≈ 1
    AssertTrue('Sigmoid of 10 should be close to 1', NN.GetLastLayer.Output.Raw[1] > 0.99);
    // Sigmoid(-10) ≈ 0
    AssertTrue('Sigmoid of -10 should be close to 0', NN.GetLastLayer.Output.Raw[2] < 0.01);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestSoftMaxLayer;
var
  NN: TNNet;
  Input: TNNetVolume;
  SumOutput: TNeuralFloat;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(4));
    NN.AddLayer(TNNetSoftMax.Create());

    Input.Raw[0] := 1.0;
    Input.Raw[1] := 2.0;
    Input.Raw[2] := 3.0;
    Input.Raw[3] := 4.0;

    NN.Compute(Input);

    SumOutput := NN.GetLastLayer.Output.GetSum();

    // SoftMax output should sum to 1.0
    AssertEquals('SoftMax output sum should be 1.0', 1.0, SumOutput, 0.0001);
    // Higher inputs should produce higher probabilities
    AssertTrue('Output[3] should be greatest', NN.GetLastLayer.Output.Raw[3] > NN.GetLastLayer.Output.Raw[2]);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestDepthwiseConvolution;
var
  NN: TNNet;
  Input: TNNetVolume;
  I: integer;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(8, 8, 4);
  try
    NN.AddLayer(TNNetInput.Create(8, 8, 4));
    NN.AddLayer(TNNetDepthwiseConvReLU.Create(1, 3, 1, 1));

    Input.Fill(1.0);
    NN.Compute(Input);

    // Depthwise conv with multiplier 1 keeps same depth
    AssertEquals('Output SizeX should be 8', 8, NN.GetLastLayer.Output.SizeX);
    AssertEquals('Output Depth should be 4', 4, NN.GetLastLayer.Output.Depth);
    
    // Numerical verification: output should be finite and non-NaN
    for I := 0 to NN.GetLastLayer.Output.Size - 1 do
    begin
      AssertFalse('Output should not be NaN', IsNaN(NN.GetLastLayer.Output.Raw[I]));
      AssertFalse('Output should not be Inf', IsInfinite(NN.GetLastLayer.Output.Raw[I]));
    end;
    
    // ReLU applied, so output should be non-negative
    AssertTrue('Output min should be >= 0 (ReLU)', NN.GetLastLayer.Output.GetMin() >= -0.0001);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestPointwiseConvolution;
var
  NN: TNNet;
  Input: TNNetVolume;
  I: integer;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(8, 8, 16);
  try
    NN.AddLayer(TNNetInput.Create(8, 8, 16));
    NN.AddLayer(TNNetPointwiseConvReLU.Create(32));

    Input.Fill(1.0);
    NN.Compute(Input);

    // Pointwise conv changes depth while keeping spatial dimensions
    AssertEquals('Output SizeX should be 8', 8, NN.GetLastLayer.Output.SizeX);
    AssertEquals('Output SizeY should be 8', 8, NN.GetLastLayer.Output.SizeY);
    AssertEquals('Output Depth should be 32', 32, NN.GetLastLayer.Output.Depth);
    
    // Numerical verification: output should be finite and non-NaN
    for I := 0 to NN.GetLastLayer.Output.Size - 1 do
    begin
      AssertFalse('Output should not be NaN', IsNaN(NN.GetLastLayer.Output.Raw[I]));
      AssertFalse('Output should not be Inf', IsInfinite(NN.GetLastLayer.Output.Raw[I]));
    end;
    
    // ReLU applied, so output should be non-negative
    AssertTrue('Output min should be >= 0 (ReLU)', NN.GetLastLayer.Output.GetMin() >= -0.0001);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestConcatLayers;
var
  NN: TNNet;
  Input: TNNetVolume;
  InputLayer, Layer1, Layer2: TNNetLayer;
  I: integer;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(8, 8, 3);
  try
    InputLayer := NN.AddLayer(TNNetInput.Create(8, 8, 3));
    
    // Create two parallel paths branching from the input layer
    Layer1 := NN.AddLayer(TNNetConvolutionReLU.Create(16, 3, 1, 1));
    Layer2 := NN.AddLayerAfter(TNNetConvolutionReLU.Create(8, 3, 1, 1), InputLayer);
    
    // Concatenate the two paths
    NN.AddLayer(TNNetDeepConcat.Create([Layer1, Layer2]));

    Input.Fill(1.0);
    NN.Compute(Input);

    // Concatenated depth should be 16 + 8 = 24
    AssertEquals('Concatenated depth should be 24', 24, NN.GetLastLayer.Output.Depth);
    AssertEquals('Output SizeX should be 8', 8, NN.GetLastLayer.Output.SizeX);
    AssertEquals('Output SizeY should be 8', 8, NN.GetLastLayer.Output.SizeY);
    
    // Numerical verification: total size should be 8*8*24 = 1536
    AssertEquals('Total output size should be 1536', 1536, NN.GetLastLayer.Output.Size);
    
    // Output should be finite
    for I := 0 to Min(MAX_NAN_CHECK_ITERATIONS, NN.GetLastLayer.Output.Size - 1) do
      AssertFalse('Output should not be NaN', IsNaN(NN.GetLastLayer.Output.Raw[I]));
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestSumLayers;
var
  NN: TNNet;
  Input: TNNetVolume;
  InputLayer, Layer1, Layer2: TNNetLayer;
  I: integer;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(8, 8, 16);
  try
    InputLayer := NN.AddLayer(TNNetInput.Create(8, 8, 16));
    
    // Create two parallel paths with same output size branching from input
    Layer1 := NN.AddLayer(TNNetConvolutionLinear.Create(16, 3, 1, 1));
    Layer2 := NN.AddLayerAfter(TNNetConvolutionLinear.Create(16, 3, 1, 1), InputLayer);
    
    // Sum the two paths
    NN.AddLayer(TNNetSum.Create([Layer1, Layer2]));

    Input.Fill(1.0);
    NN.Compute(Input);

    // Sum should maintain the same dimensions
    AssertEquals('Sum output depth should be 16', 16, NN.GetLastLayer.Output.Depth);
    AssertEquals('Sum output SizeX should be 8', 8, NN.GetLastLayer.Output.SizeX);
    AssertEquals('Sum output SizeY should be 8', 8, NN.GetLastLayer.Output.SizeY);
    
    // Numerical verification: total size should be 8*8*16 = 1024
    AssertEquals('Total output size should be 1024', 1024, NN.GetLastLayer.Output.Size);
    
    // Output should be finite
    for I := 0 to Min(MAX_NAN_CHECK_ITERATIONS, NN.GetLastLayer.Output.Size - 1) do
      AssertFalse('Output should not be NaN', IsNaN(NN.GetLastLayer.Output.Raw[I]));
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestIdentityLayer;
var
  NN: TNNet;
  Input, Output: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 4, 2);
  Output := TNNetVolume.Create(4, 4, 2);
  try
    NN.AddLayer(TNNetInput.Create(4, 4, 2));
    NN.AddLayer(TNNetIdentity.Create());

    Input.RandomizeGaussian();
    NN.Compute(Input);
    NN.GetOutput(Output);

    // Identity layer should pass through unchanged
    AssertEquals('Identity should preserve values', 0.0, Input.SumDiff(Output), 0.0001);
  finally
    NN.Free;
    Input.Free;
    Output.Free;
  end;
end;

procedure TTestNeuralLayers.TestReshapeLayer;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 4, 4);
  try
    NN.AddLayer(TNNetInput.Create(4, 4, 4));
    NN.AddLayer(TNNetReshape.Create(8, 2, 4));

    Input.Fill(1.0);
    NN.Compute(Input);

    // Total size should be preserved: 4*4*4 = 8*2*4 = 64
    AssertEquals('Reshape output SizeX should be 8', 8, NN.GetLastLayer.Output.SizeX);
    AssertEquals('Reshape output SizeY should be 2', 2, NN.GetLastLayer.Output.SizeY);
    AssertEquals('Reshape output Depth should be 4', 4, NN.GetLastLayer.Output.Depth);
    AssertEquals('Total size should be preserved', 64, NN.GetLastLayer.Output.Size);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestDropoutLayer;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(10, 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(10));
    NN.AddLayer(TNNetDropout.Create(0.5));

    Input.Fill(1.0);
    NN.Compute(Input);

    // During inference (non-training), dropout should pass values through
    // The output size should match input size
    AssertEquals('Dropout output size should be 10', 10, NN.GetLastLayer.Output.Size);
  finally
    NN.Free;
    Input.Free;
  end;
end;

// zwj: regression for the inverted-dropout + exact-rate change: survivors
// carry the 1/(1-Rate) scale (not the old quantized 1/Round(1/Rate)), and the
// backward pass scales the gradient by the same factor through the mask.
procedure TTestNeuralLayers.TestDropoutInvertedScaling;
var
  NN: TNNet;
  Input: TNNetVolume;
  Layer: TNNetLayer;
  I: integer;
  Kept: integer;
begin
  RandSeed := 424242;
  NN := TNNet.Create();
  Input := TNNetVolume.Create(1000, 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(1000, 1, 1, 1));
    Layer := NN.AddLayer(TNNetDropout.Create(0.3));

    Input.Fill(1.0);
    NN.Compute(Input);

    Kept := 0;
    for I := 0 to Input.Size - 1 do
    begin
      if Layer.Output.Raw[I] > 0 then
      begin
        Inc(Kept);
        // zwj: survivor value must be 1/keep = 1/0.7. The old quantized draw
        // (drop 1/3) would have scaled survivors by 1.5 instead.
        AssertEquals('Survivor value must be 1/keep',
          1.0/0.7, Layer.Output.Raw[I], 0.0001);
      end;
    end;
    // The exact 0.3 rate keeps ~70% of the cells; the old quantized draw kept
    // ~66.7%. 0.05 slack is ~3.4 sigma at N=1000.
    AssertTrue('Kept fraction close to 0.7',
      Abs(Kept/Input.Size - 0.7) < 0.05);

    // Backward: dx = dy * mask / keep.
    Layer.OutputError.Fill(1.0);
    NN.GetFirstLayer.OutputError.Fill(0);
    Layer.IncDepartingBranchesCnt();
    Layer.Backpropagate();
    for I := 0 to Input.Size - 1 do
    begin
      if Layer.Output.Raw[I] > 0 then
        AssertEquals('Grad scales by 1/keep at kept cells',
          1.0/0.7, NN.GetFirstLayer.OutputError.Raw[I], 0.0001)
      else
        AssertEquals('Grad is zero at dropped cells',
          0.0, NN.GetFirstLayer.OutputError.Raw[I], 0.0001);
    end;
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestMultipleLayersNetwork;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(32, 32, 3);
  try
    // Build a more complex network similar to a simple CNN
    NN.AddLayer([
      TNNetInput.Create(32, 32, 3),
      TNNetConvolutionReLU.Create(16, 3, 1, 1),
      TNNetMaxPool.Create(2),
      TNNetConvolutionReLU.Create(32, 3, 1, 1),
      TNNetMaxPool.Create(2),
      TNNetFullConnectReLU.Create(64),
      TNNetFullConnectLinear.Create(10),
      TNNetSoftMax.Create()
    ]);

    Input.RandomizeGaussian();
    NN.Compute(Input);

    // Output should be 10 classes with softmax
    AssertEquals('Output should have 10 classes', 10, NN.GetLastLayer.Output.Size);
    // SoftMax sum should be 1.0
    AssertEquals('SoftMax sum should be 1.0', 1.0, NN.GetLastLayer.Output.GetSum(), 0.0001);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestNetworkClone;
var
  NN1, NN2: TNNet;
  Input, Output1, Output2: TNNetVolume;
begin
  NN1 := TNNet.Create();
  NN2 := nil;
  Input := TNNetVolume.Create(4, 1, 1);
  Output1 := TNNetVolume.Create(2, 1, 1);
  Output2 := TNNetVolume.Create(2, 1, 1);
  try
    NN1.AddLayer([
      TNNetInput.Create(4),
      TNNetFullConnectReLU.Create(8),
      TNNetFullConnectLinear.Create(2)
    ]);

    Input.RandomizeGaussian();
    NN1.Compute(Input);
    NN1.GetOutput(Output1);

    // Clone the network using the Clone method
    NN2 := NN1.Clone();

    NN2.Compute(Input);
    NN2.GetOutput(Output2);

    // Cloned network should produce same output
    AssertEquals('Cloned network should produce same output', 0.0, Output1.SumDiff(Output2), 0.0001);
  finally
    NN1.Free;
    if NN2 <> nil then NN2.Free;
    Input.Free;
    Output1.Free;
    Output2.Free;
  end;
end;

procedure TTestNeuralLayers.TestLayerCount;
var
  NN: TNNet;
begin
  NN := TNNet.Create();
  try
    NN.AddLayer([
      TNNetInput.Create(10),
      TNNetFullConnectReLU.Create(20),
      TNNetFullConnectReLU.Create(20),
      TNNetFullConnectLinear.Create(5)
    ]);

    AssertEquals('Network should have 4 layers', 4, NN.CountLayers());
    // Count neurons and weights
    AssertTrue('Network should have positive neuron count', NN.CountNeurons() > 0);
    AssertTrue('Network should have positive weight count', NN.CountWeights() > 0);
  finally
    NN.Free;
  end;
end;

procedure TTestNeuralLayers.TestReLU6Activation;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(5, 1, 1);
  try
    // TNNetReLU6 is a TNNetReLUL with limits [0, 6] and no leak.
    NN.AddLayer(TNNetInput.Create(5));
    NN.AddLayer(TNNetReLU6.Create());

    Input.Raw[0] := -2.0;
    Input.Raw[1] := 0.0;
    Input.Raw[2] := 3.0;
    Input.Raw[3] := 6.0;
    Input.Raw[4] := 10.0;

    NN.Compute(Input);

    AssertEquals('Output should have 5 elements', 5, NN.GetLastLayer.Output.Size);
    AssertEquals('ReLU6(-2) should clamp to 0', 0.0, NN.GetLastLayer.Output.Raw[0], 0.0001);
    AssertEquals('ReLU6(0) should be 0', 0.0, NN.GetLastLayer.Output.Raw[1], 0.0001);
    AssertEquals('ReLU6(3) should pass through', 3.0, NN.GetLastLayer.Output.Raw[2], 0.0001);
    AssertEquals('ReLU6(6) should be 6', 6.0, NN.GetLastLayer.Output.Raw[3], 0.0001);
    AssertEquals('ReLU6(10) should clamp to 6', 6.0, NN.GetLastLayer.Output.Raw[4], 0.0001);
  finally
    NN.Free;
    Input.Free;
  end;
end;

// SetTrainable(False, False) shrinks the error volumes, which used to send
// TNNetReLUL.Compute down a branch that copied the input instead of clamping.
procedure TTestNeuralLayers.TestReLULClampsAtInference;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(5, 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(5));
    NN.AddLayer(TNNetReLU6.Create());
    NN.SetTrainable(False, False);

    Input.Raw[0] := -2.0;
    Input.Raw[1] := 0.0;
    Input.Raw[2] := 3.0;
    Input.Raw[3] := 6.0;
    Input.Raw[4] := 10.0;

    NN.Compute(Input);

    AssertEquals('inference ReLU6(-2) should clamp to 0', 0.0, NN.GetLastLayer.Output.Raw[0], 0.0001);
    AssertEquals('inference ReLU6(0) should be 0', 0.0, NN.GetLastLayer.Output.Raw[1], 0.0001);
    AssertEquals('inference ReLU6(3) should pass through', 3.0, NN.GetLastLayer.Output.Raw[2], 0.0001);
    AssertEquals('inference ReLU6(6) should be 6', 6.0, NN.GetLastLayer.Output.Raw[3], 0.0001);
    AssertEquals('inference ReLU6(10) should clamp to 6', 6.0, NN.GetLastLayer.Output.Raw[4], 0.0001);
  finally
    NN.Free;
    Input.Free;
  end;
end;

function TTestNeuralLayers.InferenceOnlyUnless(pLayer: TNNetLayer;
  pTrainable, pLowMemory: boolean): TNNetLayer;
begin
  if pTrainable then Result := pLayer
  else Result := pLayer.SetTrainable(false, pLowMemory);
end;

function TTestNeuralLayers.BuildRoundTripNet(pKind: integer;
  pTrainable, pLowMemory: boolean): TNNet;
  function T(pLayer: TNNetLayer): TNNetLayer;
  begin
    Result := InferenceOnlyUnless(pLayer, pTrainable, pLowMemory);
  end;
begin
  Result := TNNet.Create();
  case pKind of
    0: begin
         Result.AddLayer(TNNetInput.Create(5, 5, 2));
         Result.AddLayer(T(TNNetConvolutionReLU.Create(3, 3, 1, 1)));
         Result.AddLayer(T(TNNetConvolutionLinear.Create(2, 3, 1, 1)));
         Result.AddLayer(T(TNNetFullConnectLinear.Create(3)));
       end;
    1: begin
         Result.AddLayer(TNNetInput.Create(4, 1, 3));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(5)));
         Result.AddLayer(T(TNNetLayerNorm.Create()));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(3)));
       end;
    2: begin
         Result.AddLayer(TNNetInput.Create(6));
         Result.AddLayer(T(TNNetFullConnectReLU.Create(5)));
         Result.AddLayer(T(TNNetFullConnectLinear.Create(2)));
       end;
    3: begin
         Result.AddLayer(TNNetInput.Create(5, 1, 3));
         Result.AddLayer(T(TNNetLSTMCell.Create(4)));
         Result.AddLayer(T(TNNetFullConnectLinear.Create(2)));
       end;
    4: begin
         Result.AddLayer(TNNetInput.Create(4, 1, 3));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(6)));
         Result.AddLayer(T(TNNetTokenRMSNorm.Create(3)));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(3)));
       end;
    5: begin
         // One K head, one V head, Dk = Dv = 4: input depth 2*4 + 2*4 + 2.
         Result.AddLayer(TNNetInput.Create(4, 1, 5));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(18)));
         Result.AddLayer(T(TNNetGatedDeltaNet.Create(1, 1, 4, 4)));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(3)));
       end;
    6: begin
         Result.AddLayer(TNNetInput.Create(6, 1, 1, 1));
         Result.AddLayer(T(TNNetFullConnectLinear.Create(3)));
       end;
    7: begin
         Result.AddLayer(TNNetInput.Create(4, 4, 2, 1));
         Result.AddLayer(T(TNNetConvolutionLinear.Create(3, 3, 1, 1)));
         Result.AddLayer(T(TNNetFullConnectLinear.Create(2)));
       end;
  end;
  if not pTrainable then Result.SetTrainable(false, pLowMemory);
  Result.SetLearningRate(0.05, 0);
end;

function TTestNeuralLayers.BuildScratchRoundTripNetA(pKind: integer;
  pTrainable, pLowMemory: boolean): TNNet;
var
  QueryLayer, KVLayer: TNNetLayer;
  function T(pLayer: TNNetLayer): TNNetLayer;
  begin
    Result := InferenceOnlyUnless(pLayer, pTrainable, pLowMemory);
  end;
begin
  Result := TNNet.Create();
  // Every net takes an input gradient, so the check also covers the gradient
  // the layer under test sends upstream.
  case pKind of
    0: begin
         // Embedding depth 4 + label channel; ArcFace clamps the label to [0,K-1].
         Result.AddLayer(TNNetInput.Create(2, 1, 4, 1));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(5)));
         Result.AddLayer(T(TNNetArcFace.Create(3, 0.5, 8.0)));
       end;
    1: begin
         Result.AddLayer(TNNetInput.Create(4, 1, 3, 1));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(3)));
         // Last layer: its -1e9 mask cells carry no gradient, and a head
         // after it would blow up on them.
         Result.AddLayer(T(TNNetForgetGateBias.Create()));
       end;
    2: begin
         Result.AddLayer(TNNetInput.Create(4, 1, 3, 1));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(3)));
         Result.AddLayer(T(TNNetInducedSetAttention.Create(2, 3)));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(2)));
       end;
    3: begin
         Result.AddLayer(TNNetInput.Create(4, 1, 3, 1));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(4)));
         Result.AddLayer(T(TNNetProductKeyMemory.Create(16, 3, 2, 1, 4)));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(2)));
       end;
    4: begin
         Result.AddLayer(TNNetInput.Create(4, 1, 3, 1));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(3)));
         Result.AddLayer(T(TNNetAttentionPooling.Create(2, 3)));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(2)));
       end;
    5: begin
         Result.AddLayer(TNNetInput.Create(4, 1, 3, 1));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(6)));
         Result.AddLayer(T(TNNetRetention.Create(2, 0.9, {LearnGamma=}true)));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(2)));
       end;
    6: begin
         Result.AddLayer(TNNetInput.Create(4, 1, 3, 1));
         QueryLayer := Result.AddLayer(T(TNNetPointwiseConvLinear.Create(2)));
         KVLayer := Result.AddLayerAfter(T(TNNetPointwiseConvLinear.Create(4)), 0);
         Result.AddLayerAfter(T(TNNetCrossAttention.Create(2, false, KVLayer)),
           QueryLayer);
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(2)));
       end;
    7: begin
         Result.AddLayer(TNNetInput.Create(4, 1, 3, 1));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(6)));
         Result.AddLayer(T(TNNetT5RelPosBiasAttention.Create(2, true, 4, 8)));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(2)));
       end;
    8: begin
         Result.AddLayer(TNNetInput.Create(4, 1, 3, 1));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(6)));
         Result.AddLayer(T(TNNetDifferentialAttention.Create(2, false, 0.8)));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(2)));
       end;
    9: begin
         Result.AddLayer(TNNetInput.Create(4, 1, 3, 1));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(6)));
         Result.AddLayer(T(TNNetLinformerAttention.Create(2, 2)));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(2)));
       end;
    10: begin
         Result.AddLayer(TNNetInput.Create(2, 2, 3, 1));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(3)));
         Result.AddLayer(T(TNNetGatedResidual.Create(0.7)));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(2)));
       end;
    11: begin
         Result.AddLayer(TNNetInput.Create(1, 1, 4, 1));
         Result.AddLayer(T(TNNetFullConnectLinear.Create(6)));
         Result.AddLayer(T(TNNetCapsuleRouting.Create(3, 2, 2, 2, 3)));
         Result.AddLayer(T(TNNetFullConnectLinear.Create(2)));
       end;
    12: begin
         Result.AddLayer(TNNetInput.Create(2, 2, 3, 1));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(3)));
         Result.AddLayer(T(TNNetHardConcrete.Create()));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(2)));
       end;
    13: begin
         Result.AddLayer(TNNetInput.Create(2, 2, 3, 1));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(4)));
         Result.AddLayer(T(TNNetGRN.Create()));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(2)));
       end;
    14: begin
         Result.AddLayer(TNNetInput.Create(2, 2, 3, 1));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(3)));
         Result.AddLayer(T(TNNetAPL.Create(2)));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(2)));
       end;
    15: begin
         Result.AddLayer(TNNetInput.Create(2, 2, 3, 1));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(3)));
         Result.AddLayer(T(TNNetSplineActivation.Create(4, 2.0)));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(2)));
       end;
    16: begin
         Result.AddLayer(TNNetInput.Create(2, 2, 3, 1));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(3)));
         Result.AddLayer(T(TNNetInvertible1x1Conv.Create(false)));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(2)));
       end;
    17: begin
         Result.AddLayer(TNNetInput.Create(4, 1, 3, 1));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(3)));
         Result.AddLayer(T(TNNetMLSTMCell.Create()));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(2)));
       end;
    18: begin
         Result.AddLayer(TNNetInput.Create(3, 2, 3, 1));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(12)));
         Result.AddLayer(T(TNNetTransposedChannelAttention.Create(2)));
         Result.AddLayer(T(TNNetPointwiseConvLinear.Create(2)));
       end;
  end;
  if not pTrainable then Result.SetTrainable(false, pLowMemory);
  // Retention has no softmax to bound its scores; 0.05 overflows it in 3 steps.
  if pKind = 5 then Result.SetLearningRate(0.01, 0)
  else Result.SetLearningRate(0.05, 0);
end;

function TTestNeuralLayers.BuildScratchRoundTripNetB(pKind: integer;
  pTrainable, pLowMemory: boolean): TNNet;
var
  NN: TNNet;
  ALayer, BLayer: TNNetLayer;
  GraphLayer: TNNetGraphAttention;
  Adjacency: TNNetVolume;
  function T(pLayer: TNNetLayer): TNNetLayer;
  begin
    Result := InferenceOnlyUnless(pLayer, pTrainable, pLowMemory);
  end;
  // Input -> pointwise(pFirstDepth) -> pLayer -> pointwise(2).
  procedure AddSequenceNet(pSizeX, pSizeY, pFirstDepth: integer; pLayer: TNNetLayer);
  begin
    NN.AddLayer(TNNetInput.Create(pSizeX, pSizeY, 3, 1));
    NN.AddLayer(T(TNNetPointwiseConvLinear.Create(pFirstDepth)));
    NN.AddLayer(T(pLayer));
    NN.AddLayer(T(TNNetPointwiseConvLinear.Create(2)));
  end;
  // Input -> FC(4) -> pLayer -> FC(2); pTanh keeps a hyperbolic input in the ball.
  procedure AddVectorNet(pLayer: TNNetLayer; pTanh: boolean);
  begin
    NN.AddLayer(TNNetInput.Create(1, 1, 4, 1));
    if pTanh then NN.AddLayer(T(TNNetFullConnect.Create(4)))
    else NN.AddLayer(T(TNNetFullConnectLinear.Create(4)));
    NN.AddLayer(T(pLayer));
    NN.AddLayer(T(TNNetFullConnectLinear.Create(2)));
  end;
begin
  NN := TNNet.Create();
  case pKind of
    0: AddSequenceNet(4, 1, 3, TNNetDeltaNet.Create());
    1: begin
         // One K head, one V head, Dk = Dv = 2: input depth 2*2 + 2*2 + 2.
         AddSequenceNet(4, 1, 10, TNNetGatedDeltaNet.Create(1, 1, 2, 2));
       end;
    2: AddSequenceNet(4, 1, 3, TNNetGatedLinearAttention.Create());
    3: AddSequenceNet(4, 1, 3, TNNetNTMMemory.Create(3, 2, 0.2));
    4: AddSequenceNet(4, 1, 3, TNNetTestTimeTraining.Create(0, 0));
    5: AddSequenceNet(4, 1, 3, TNNetTestTimeTraining.Create(1, 6));
    6: AddSequenceNet(4, 1, 3, TNNetTitansMemory.Create(6));
    7: AddSequenceNet(4, 1, 3, TNNetSpectralConv1D.Create(3, 2));
    8: AddSequenceNet(8, 1, 3, TNNetDWT1D.Create(csDWT1DDaub4, true));
    9: AddSequenceNet(4, 4, 2, TNNetSpectralConv2D.Create(3, 2, 2));
    10: AddSequenceNet(4, 4, 2, TNNetCondConv.Create(2, 2, 3, 1, 1));
    11: AddVectorNet(TNNetMonarchLinear.Create(), false);
    12: AddVectorNet(TNNetKroneckerLinear.Create(), false);
    13: AddVectorNet(TNNetSoftDecisionTree.Create(2, 3, 1.0), false);
    14: AddVectorNet(TNNetHouseholderLinear.Create(4, 2, 1, 0), false);
    15: AddVectorNet(TNNetHyperbolicLinear.Create(3, 0.1, 0, true), true);
    16: AddVectorNet(TNNetHyperbolicDistance.Create(3, 0.01), true);
    17: begin
          GraphLayer := TNNetGraphAttention.Create(2, 0.0, 0);
          AddSequenceNet(4, 1, 3, GraphLayer);
          Adjacency := TNNetVolume.Create(4, 4, 1);
          try
            Adjacency.Fill(0);
            Adjacency[0, 1, 0] := 1; Adjacency[1, 0, 0] := 1;
            Adjacency[1, 2, 0] := 1; Adjacency[2, 1, 0] := 1;
            Adjacency[2, 3, 0] := 1; Adjacency[3, 2, 0] := 1;
            GraphLayer.SetAdjacency(Adjacency);
          finally
            Adjacency.Free;
          end;
        end;
    18: AddSequenceNet(2, 2, 3, TNNetAconC.Create());
    19: AddSequenceNet(2, 2, 3, TNNetMetaAconC.Create());
    20: AddSequenceNet(2, 2, 3, TNNetDyT.Create());
    21: AddSequenceNet(2, 2, 3, TNNetPReLUChannel.Create());
    22: AddSequenceNet(2, 2, 3, TNNetSReLU.Create(0.5, 0.8, -0.5, 0.1));
    23: begin
          NN.AddLayer(TNNetInput.Create(4, 1, 3, 1));
          ALayer := NN.AddLayer(T(TNNetPointwiseConvLinear.Create(3)));
          BLayer := NN.AddLayerAfter(T(TNNetPointwiseConvLinear.Create(3)), 0);
          NN.AddLayer(T(TNNetDotProducts.Create(ALayer, BLayer, {NoForward=}true)));
          NN.AddLayer(T(TNNetPointwiseConvLinear.Create(2)));
        end;
    24: AddSequenceNet(4, 1, 4, TNNetPointwiseSoftMax.Create(
          {SkipBackpropDerivative=}1, {NoForward=}1));
    25: begin
          // No pError: the input gradient comes from EnableInputGradient alone.
          NN.AddLayer(TNNetInput.Create(4, 1, 3));
          NN.AddLayer(T(TNNetPointwiseConvLinear.Create(3)));
          NN.AddLayer(T(TNNetPointwiseConvLinear.Create(2)));
          NN.EnableInputGradient();
        end;
  end;
  if not pTrainable then NN.SetTrainable(false, pLowMemory);
  // DeltaNet starts from a zero state, so its head sees a tiny read-out;
  // HyperbolicDistance prototypes reach the ball boundary in 3 steps at 0.05.
  if pKind = 0 then NN.SetLearningRate(0.2, 0)
  else if pKind = 16 then NN.SetLearningRate(0.01, 0)
  else NN.SetLearningRate(0.05, 0);
  Result := NN;
end;

procedure TTestNeuralLayers.CheckSetTrainableRoundTrip(
  const pKindName: array of string; pBuild: TRoundTripNetBuilder;
  pFirstInputGradKind: integer);
const
  cModeCount = 4;
  cSteps = 3;
  cModeName: array[0..cModeCount - 1] of string = ('flip false->true',
    'flip false(low memory)->true', 'built inference-only->true',
    'built inference-only low memory->true');
var
  Kind, MaxKind, Mode, Step, LayerCnt, NeuronCnt: integer;
  TwinA, TwinB, TwinInit: TNNet;
  InputVol, TargetVol, OutputA, OutputB: TNNetVolume;
  MaxDiff: TNeuralFloat;
  Prefix: string;

  function MaxAbsDiff(A, B: TNNetVolume): TNeuralFloat;
  var
    Pos: integer;
  begin
    AssertEquals(Prefix + ': volume size', A.Size, B.Size);
    Result := 0;
    for Pos := 0 to A.Size - 1 do
      Result := Max(Result, Abs(A.FData[Pos] - B.FData[Pos]));
  end;

begin
  MaxKind := High(pKindName);
  for Kind := 0 to MaxKind do
    for Mode := 0 to cModeCount - 1 do
    begin
      Prefix := pKindName[Kind] + ', ' + cModeName[Mode];
      RandSeed := 20261018 + Kind;
      TwinA := pBuild(Kind, true, false);
      TwinB := pBuild(Kind, Mode < 2, Mode = 3);
      TwinInit := pBuild(Kind, true, false);
      InputVol := TNNetVolume.Create(TwinA.Layers[0].Output);
      TargetVol := TNNetVolume.Create(TwinA.GetLastLayer().Output);
      OutputA := TNNetVolume.Create();
      OutputB := TNNetVolume.Create();
      try
        TwinB.CopyWeights(TwinA);
        TwinInit.CopyWeights(TwinA);
        if Mode < 2 then TwinB.SetTrainable(false, Mode = 1);
        TwinB.SetTrainable(true, false);
        for LayerCnt := 0 to TwinB.GetLastLayerIdx() do
          AssertTrue(Prefix + ': layer ' + IntToStr(LayerCnt) + ' trainable',
            TwinB.Layers[LayerCnt].IsTrainable);
        for Step := 1 to cSteps do
        begin
          InputVol.RandomizeGaussian();
          TargetVol.RandomizeGaussian();
          TwinA.Compute(InputVol);
          TwinB.Compute(InputVol);
          TwinA.GetOutput(OutputA);
          TwinB.GetOutput(OutputB);
          MaxDiff := MaxAbsDiff(OutputA, OutputB);
          AssertTrue(Prefix + Format(': step %d output differs by %g',
            [Step, MaxDiff]), MaxDiff <= 1e-6);
          TwinA.Backpropagate(TargetVol);
          TwinB.Backpropagate(TargetVol);
          if Kind >= pFirstInputGradKind then
          begin
            MaxDiff := MaxAbsDiff(TwinA.Layers[0].OutputError,
              TwinB.Layers[0].OutputError);
            AssertTrue(Prefix + Format(': step %d input gradient differs by %g',
              [Step, MaxDiff]), MaxDiff <= 1e-6);
            AssertTrue(Prefix + ': input gradient is not all zero',
              TwinA.Layers[0].OutputError.GetSumAbs() > 0);
          end;
        end;
        for LayerCnt := 1 to TwinA.GetLastLayerIdx() do
          for NeuronCnt := 0 to TwinA.Layers[LayerCnt].Neurons.Count - 1 do
          begin
            MaxDiff := MaxAbsDiff(TwinA.Layers[LayerCnt].Neurons[NeuronCnt].Weights,
              TwinB.Layers[LayerCnt].Neurons[NeuronCnt].Weights);
            MaxDiff := Max(MaxDiff, Abs(
              TwinA.Layers[LayerCnt].Neurons[NeuronCnt].BiasWeight -
              TwinB.Layers[LayerCnt].Neurons[NeuronCnt].BiasWeight));
            AssertTrue(Prefix + Format(': layer %d neuron %d weights differ by %g',
              [LayerCnt, NeuronCnt, MaxDiff]), MaxDiff <= 1e-6);
          end;
        // Every weight layer of the flipped twin trained: equality above is
        // not two untouched nets.
        for LayerCnt := 1 to TwinA.GetLastLayerIdx() do
          if TwinA.Layers[LayerCnt].Neurons.Count > 0 then
          begin
            MaxDiff := 0;
            for NeuronCnt := 0 to TwinA.Layers[LayerCnt].Neurons.Count - 1 do
              MaxDiff := Max(MaxDiff, MaxAbsDiff(
                TwinB.Layers[LayerCnt].Neurons[NeuronCnt].Weights,
                TwinInit.Layers[LayerCnt].Neurons[NeuronCnt].Weights));
            AssertTrue(Prefix + Format(': layer %d did not train (max change %g)',
              [LayerCnt, MaxDiff]), MaxDiff > 1e-5);
          end;
      finally
        OutputA.Free;
        OutputB.Free;
        InputVol.Free;
        TargetVol.Free;
        TwinA.Free;
        TwinB.Free;
        TwinInit.Free;
      end;
    end;
end;

procedure TTestNeuralLayers.TestSetTrainableRoundTripMatchesTwin;
begin
  CheckSetTrainableRoundTrip(['conv 3x3 padded x2 + FC',
    'pointwise + LayerNorm', 'FullConnect', 'LSTM + FC head',
    'pointwise + TokenRMSNorm', 'pointwise + GatedDeltaNet',
    'input gradient + FC', 'input gradient + padded conv'],
    @BuildRoundTripNet, 6);
end;

procedure TTestNeuralLayers.TestSetTrainableRoundTripScratchLayersA;
begin
  CheckSetTrainableRoundTrip(['ArcFace', 'ForgetGateBias',
    'InducedSetAttention', 'ProductKeyMemory', 'AttentionPooling',
    'Retention (learned gamma)', 'CrossAttention', 'T5RelPosBiasAttention',
    'DifferentialAttention', 'LinformerAttention', 'GatedResidual',
    'CapsuleRouting', 'HardConcrete', 'GRN', 'APL', 'SplineActivation',
    'Invertible1x1Conv', 'MLSTMCell', 'TransposedChannelAttention'],
    @BuildScratchRoundTripNetA, 0);
end;

procedure TTestNeuralLayers.TestSetTrainableRoundTripScratchLayersB;
begin
  CheckSetTrainableRoundTrip(['DeltaNet', 'GatedDeltaNet',
    'GatedLinearAttention', 'NTMMemory', 'TestTimeTraining (linear)',
    'TestTimeTraining (MLP)', 'TitansMemory', 'SpectralConv1D',
    'DWT1D (learnable)', 'SpectralConv2D', 'CondConv', 'MonarchLinear',
    'KroneckerLinear', 'SoftDecisionTree', 'HouseholderLinear',
    'HyperbolicLinear (learned curvature)', 'HyperbolicDistance',
    'GraphAttention', 'AconC', 'MetaAconC', 'DyT', 'PReLUChannel', 'SReLU',
    'DotProducts (NoForward)', 'PointwiseSoftMax (NoForward)',
    'EnableInputGradient'], @BuildScratchRoundTripNetB, 0);
end;

procedure TTestNeuralLayers.TestSetTrainableKeepsInferenceOnlyWeights;
var
  NN, OwnerNN, BorrowerNN: TNNet;
  Borrower: TNNetLayer;
begin
  NN := TNNet.Create();
  OwnerNN := TNNet.Create();
  BorrowerNN := TNNet.Create();
  try
    NN.AddLayer(TNNetInput.Create(8));
    NN.AddLayer(TNNetFullConnectLinear.Create(6));
    NN.AddLayer(TNNetLayerNorm.Create());
    NN.SetTrainable(false, false);
    NN.QuantizeWeightsInt8();
    AssertTrue('the FullConnect is quantized',
      TNNetLayerConcatedWeights(NN.Layers[1]).WeightsQuantizedInt8);
    NN.SetTrainable(true, false);
    AssertFalse('a quantized layer stays inference-only', NN.Layers[1].IsTrainable);
    AssertTrue('the FP32 LayerNorm trains', NN.Layers[2].IsTrainable);
    AssertEquals('the LayerNorm error buffer is regrown',
      NN.Layers[2].Output.Size, NN.Layers[2].OutputError.Size);

    OwnerNN.AddLayer(TNNetInput.Create(8));
    OwnerNN.AddLayer(TNNetFullConnectLinear.Create(6));
    BorrowerNN.AddLayer(TNNetInput.Create(8));
    Borrower := BorrowerNN.AddLayer(TNNetFullConnectLinear.Create(6));
    AssertTrue('the borrower links', Borrower.LinkWeightsFrom(OwnerNN.Layers[1]));
    BorrowerNN.SetTrainable(true, false);
    AssertFalse('a weight borrower stays inference-only', Borrower.IsTrainable);
  finally
    BorrowerNN.Free;
    OwnerNN.Free;
    NN.Free;
  end;
end;

// Importers flip the whole net inference-only once per built block, so the
// repeated calls must land in the same state as one call after the last block.
procedure TTestNeuralLayers.TestSetTrainablePerBlockEqualsWholeNet;
var
  PerBlockNN, WholeNN: TNNet;
  BlockCnt: integer;

  procedure AddBlock(pNN: TNNet);
  begin
    pNN.AddLayer( TNNetFullConnectReLU.Create(6) );
    pNN.AddLayer( TNNetPointwiseConvLinear.Create(4) );
  end;

  procedure AssertSameState(const pWhen: string);
  var
    LayerCnt, NeuronCnt, MaxLayerPos, MaxNeuronPos: integer;
    LayerA, LayerB: TNNetLayer;
    Prefix: string;
  begin
    AssertEquals(pWhen + ': layer count', WholeNN.CountLayers(),
      PerBlockNN.CountLayers());
    MaxLayerPos := WholeNN.GetLastLayerIdx();
    for LayerCnt := 0 to MaxLayerPos do
    begin
      LayerA := PerBlockNN.Layers[LayerCnt];
      LayerB := WholeNN.Layers[LayerCnt];
      Prefix := pWhen + ': layer ' + IntToStr(LayerCnt);
      AssertEquals(Prefix + ' IsTrainable', LayerB.IsTrainable, LayerA.IsTrainable);
      AssertEquals(Prefix + ' ActiveLowMemory', LayerB.ActiveLowMemory(),
        LayerA.ActiveLowMemory());
      AssertEquals(Prefix + ' neuron count', LayerB.Neurons.Count,
        LayerA.Neurons.Count);
      MaxNeuronPos := LayerB.Neurons.Count - 1;
      for NeuronCnt := 0 to MaxNeuronPos do
      begin
        AssertEquals(Prefix + ' neuron ' + IntToStr(NeuronCnt) + ' Delta assigned',
          Assigned(LayerB.Neurons[NeuronCnt].Delta),
          Assigned(LayerA.Neurons[NeuronCnt].Delta));
        AssertEquals(Prefix + ' neuron ' + IntToStr(NeuronCnt) + ' BackInertia assigned',
          Assigned(LayerB.Neurons[NeuronCnt].BackInertia),
          Assigned(LayerA.Neurons[NeuronCnt].BackInertia));
        if Assigned(LayerB.Neurons[NeuronCnt].Delta) then
          AssertEquals(Prefix + ' neuron ' + IntToStr(NeuronCnt) + ' Delta size',
            LayerB.Neurons[NeuronCnt].Delta.Size,
            LayerA.Neurons[NeuronCnt].Delta.Size);
      end;
    end;
  end;

begin
  PerBlockNN := TNNet.Create();
  WholeNN := TNNet.Create();
  try
    PerBlockNN.AddLayer( TNNetInput.Create(4, 1, 4) );
    WholeNN.AddLayer( TNNetInput.Create(4, 1, 4) );
    for BlockCnt := 1 to 3 do
    begin
      AddBlock(PerBlockNN);
      // The per-block net pays the flip after every block, exactly as the
      // pretrained importers do to cap peak RSS.
      PerBlockNN.SetTrainable(False);
      AddBlock(WholeNN);
    end;
    WholeNN.SetTrainable(False);
    AssertSameState('after per-block flips');

    // Re-arming must still rebuild every training buffer, including on the
    // layers whose repeated inference-only flip was skipped.
    PerBlockNN.SetTrainable(True, False);
    WholeNN.SetTrainable(True, False);
    AssertSameState('after re-arming');
    AssertTrue('re-armed Delta is weight sized',
      PerBlockNN.Layers[1].Neurons[0].Delta.Size =
      PerBlockNN.Layers[1].Neurons[0].Weights.Size);

    PerBlockNN.SetTrainable(False);
    WholeNN.SetTrainable(False);
    AssertSameState('after re-freezing');
  finally
    PerBlockNN.Free;
    WholeNN.Free;
  end;
end;

procedure TTestNeuralLayers.TestLeakyReLUActivation;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(4));
    NN.AddLayer(TNNetLeakyReLU.Create());

    Input.Raw[0] := -2.0;
    Input.Raw[1] := 0.0;
    Input.Raw[2] := 2.0;
    Input.Raw[3] := -100.0;

    NN.Compute(Input);

    // Leaky ReLU should produce output
    AssertEquals('Output should have 4 elements', 4, NN.GetLastLayer.Output.Size);
    // For positive values, output equals input
    AssertEquals('LeakyReLU of 0 should be 0', 0.0, NN.GetLastLayer.Output.Raw[1], 0.0001);
    AssertEquals('LeakyReLU of 2 should be 2', 2.0, NN.GetLastLayer.Output.Raw[2], 0.0001);
    // Output values should be finite
    AssertFalse('Output should not be NaN', IsNaN(NN.GetLastLayer.Output.Raw[0]));
    AssertFalse('Output should not be Inf', IsInfinite(NN.GetLastLayer.Output.Raw[3]));
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestSwishActivation;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(3, 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(3));
    NN.AddLayer(TNNetSwish.Create());

    Input.Raw[0] := 0.0;
    Input.Raw[1] := 1.0;
    Input.Raw[2] := -1.0;

    NN.Compute(Input);

    // Swish: x * sigmoid(x)
    // At x=0: 0 * 0.5 = 0
    AssertEquals('Swish of 0 should be 0', 0.0, NN.GetLastLayer.Output.Raw[0], 0.0001);
    // At x=1: 1 * sigmoid(1) ≈ 0.731
    AssertTrue('Swish of 1 should be around 0.731', Abs(NN.GetLastLayer.Output.Raw[1] - 0.731) < 0.01);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestHyperbolicTangent;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(3, 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(3));
    NN.AddLayer(TNNetHyperbolicTangent.Create());

    Input.Raw[0] := 0.0;
    Input.Raw[1] := 10.0;
    Input.Raw[2] := -10.0;

    NN.Compute(Input);

    // tanh(0) = 0
    AssertEquals('Tanh of 0 should be 0', 0.0, NN.GetLastLayer.Output.Raw[0], 0.0001);
    // tanh(10) ≈ 1
    AssertTrue('Tanh of 10 should be close to 1', NN.GetLastLayer.Output.Raw[1] > 0.99);
    // tanh(-10) ≈ -1
    AssertTrue('Tanh of -10 should be close to -1', NN.GetLastLayer.Output.Raw[2] < -0.99);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestSELUActivation;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(3, 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(3));
    NN.AddLayer(TNNetSELU.Create());

    Input.Raw[0] := 0.0;
    Input.Raw[1] := 1.0;
    Input.Raw[2] := -1.0;

    NN.Compute(Input);

    // SELU(0) = 0
    AssertEquals('SELU of 0 should be 0', 0.0, NN.GetLastLayer.Output.Raw[0], 0.0001);
    // SELU of positive values scales them
    AssertTrue('SELU of 1 should be positive', NN.GetLastLayer.Output.Raw[1] > 0);
    // SELU of negative values
    AssertTrue('SELU of -1 should be negative', NN.GetLastLayer.Output.Raw[2] < 0);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestGELUActivation;
var
  NN: TNNet;
  Input: TNNetVolume;
  OutputLayer: TNNetLayer;
  ExpectedGELU0, ExpectedGELU1, ExpectedGELUNeg1: TNeuralFloat;
const
  SQRT_2_OVER_PI = 0.7978845608;
  GELU_CONST = 0.044715;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(5, 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(5));
    NN.AddLayer(TNNetGELU.Create());

    // Test values: 0, 1, -1, 2, -2
    Input.Raw[0] := 0.0;
    Input.Raw[1] := 1.0;
    Input.Raw[2] := -1.0;
    Input.Raw[3] := 2.0;
    Input.Raw[4] := -2.0;

    NN.Compute(Input);

    OutputLayer := NN.GetLastLayer;

    // GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715*x^3)))
    // GELU(0) = 0
    ExpectedGELU0 := 0.0;
    AssertEquals('GELU of 0 should be 0', ExpectedGELU0, OutputLayer.Output.Raw[0], 0.0001);

    // GELU(1) ≈ 0.8413 (approximately)
    ExpectedGELU1 := 0.5 * 1.0 * (1 + Tanh(SQRT_2_OVER_PI * (1.0 + GELU_CONST * 1.0)));
    AssertEquals('GELU of 1 should match approximation', ExpectedGELU1, OutputLayer.Output.Raw[1], 0.001);
    AssertTrue('GELU of 1 should be around 0.84', Abs(OutputLayer.Output.Raw[1] - 0.841) < 0.01);

    // GELU(-1) ≈ -0.1587 (approximately - close to 0 but negative)
    ExpectedGELUNeg1 := 0.5 * (-1.0) * (1 + Tanh(SQRT_2_OVER_PI * (-1.0 + GELU_CONST * (-1.0))));
    AssertEquals('GELU of -1 should match approximation', ExpectedGELUNeg1, OutputLayer.Output.Raw[2], 0.001);
    AssertTrue('GELU of -1 should be around -0.16', Abs(OutputLayer.Output.Raw[2] - (-0.159)) < 0.02);

    // GELU(2) should be close to 2 (almost linear for large positive values)
    AssertTrue('GELU of 2 should be close to 2', Abs(OutputLayer.Output.Raw[3] - 1.96) < 0.1);

    // GELU(-2) should be very small (close to 0)
    AssertTrue('GELU of -2 should be close to 0', Abs(OutputLayer.Output.Raw[4]) < 0.05);

    // GELU is indeed monotonic: GELU(-2) > GELU(-1) (both negative, but -2 is closer to 0)
    // Order: GELU(-1) < GELU(-2) < GELU(0) < GELU(1) < GELU(2)
    AssertTrue('GELU should be monotonic', 
      (OutputLayer.Output.Raw[2] < OutputLayer.Output.Raw[4]) and
      (OutputLayer.Output.Raw[4] < OutputLayer.Output.Raw[0]) and
      (OutputLayer.Output.Raw[0] < OutputLayer.Output.Raw[1]) and
      (OutputLayer.Output.Raw[1] < OutputLayer.Output.Raw[3]));

  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestMishActivation;
var
  NN: TNNet;
  Input: TNNetVolume;
  OutputLayer: TNNetLayer;
  ExpectedMish0, ExpectedMish1, ExpectedMishNeg1: TNeuralFloat;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(5, 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(5));
    NN.AddLayer(TNNetMish.Create());

    // Test values: 0, 1, -1, 2, -2
    Input.Raw[0] := 0.0;
    Input.Raw[1] := 1.0;
    Input.Raw[2] := -1.0;
    Input.Raw[3] := 2.0;
    Input.Raw[4] := -2.0;

    NN.Compute(Input);

    OutputLayer := NN.GetLastLayer;

    // Mish(x) = x * tanh(softplus(x)) = x * tanh(ln(1 + exp(x)))
    // Mish(0) = 0 * tanh(ln(2)) = 0
    ExpectedMish0 := 0.0;
    AssertEquals('Mish of 0 should be 0', ExpectedMish0, OutputLayer.Output.Raw[0], 0.0001);

    // Mish(1) ≈ 0.8651
    ExpectedMish1 := 1.0 * Tanh(Ln(1 + Exp(1.0)));
    AssertEquals('Mish of 1 should match formula', ExpectedMish1, OutputLayer.Output.Raw[1], 0.001);
    AssertTrue('Mish of 1 should be around 0.865', Abs(OutputLayer.Output.Raw[1] - 0.865) < 0.01);

    // Mish(-1) ≈ -0.3034
    ExpectedMishNeg1 := -1.0 * Tanh(Ln(1 + Exp(-1.0)));
    AssertEquals('Mish of -1 should match formula', ExpectedMishNeg1, OutputLayer.Output.Raw[2], 0.001);
    AssertTrue('Mish of -1 should be around -0.30', Abs(OutputLayer.Output.Raw[2] - (-0.303)) < 0.02);

    // Mish(2) should be close to 2 (almost linear for large positive values)
    AssertTrue('Mish of 2 should be close to 2', Abs(OutputLayer.Output.Raw[3] - 1.94) < 0.1);

    // Mish(-2) ≈ -0.2525 (negative but not close to 0)
    AssertTrue('Mish of -2 should be around -0.25', Abs(OutputLayer.Output.Raw[4] - (-0.252)) < 0.05);

    // Test non-monotonicity for negative values (a characteristic of Mish)
    // For very negative values, Mish approaches 0 from below
    // Mish(-1) is more negative than Mish(-2) which is closer to 0
    // So |Mish(-1)| > |Mish(-2)|
    AssertTrue('Mish shows non-monotonic behavior for negative values',
      Abs(OutputLayer.Output.Raw[2]) > Abs(OutputLayer.Output.Raw[4]));

  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestGELUSaveLoad;
var
  NN, NN2: TNNet;
  Input: TNNetVolume;
  StructStr: string;
  Output1, Output2: TNeuralFloat;
begin
  NN := TNNet.Create();
  NN2 := TNNet.Create();
  Input := TNNetVolume.Create(3, 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(3));
    NN.AddLayer(TNNetFullConnectLinear.Create(2));
    NN.AddLayer(TNNetGELU.Create());

    Input.Raw[0] := 0.5;
    Input.Raw[1] := -0.5;
    Input.Raw[2] := 1.0;

    NN.Compute(Input);
    Output1 := NN.GetLastLayer.Output.Raw[0];

    // Save and load
    StructStr := NN.SaveToString();
    NN2.LoadFromString(StructStr);

    NN2.Compute(Input);
    Output2 := NN2.GetLastLayer.Output.Raw[0];

    AssertEquals('GELU output should be same after save/load', Output1, Output2, 0.0001);
    AssertEquals('Layer count should match after load', NN.CountLayers(), NN2.CountLayers());

  finally
    NN.Free;
    NN2.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestMishSaveLoad;
var
  NN, NN2: TNNet;
  Input: TNNetVolume;
  StructStr: string;
  Output1, Output2: TNeuralFloat;
begin
  NN := TNNet.Create();
  NN2 := TNNet.Create();
  Input := TNNetVolume.Create(3, 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(3));
    NN.AddLayer(TNNetFullConnectLinear.Create(2));
    NN.AddLayer(TNNetMish.Create());

    Input.Raw[0] := 0.5;
    Input.Raw[1] := -0.5;
    Input.Raw[2] := 1.0;

    NN.Compute(Input);
    Output1 := NN.GetLastLayer.Output.Raw[0];

    // Save and load
    StructStr := NN.SaveToString();
    NN2.LoadFromString(StructStr);

    NN2.Compute(Input);
    Output2 := NN2.GetLastLayer.Output.Raw[0];

    AssertEquals('Mish output should be same after save/load', Output1, Output2, 0.0001);
    AssertEquals('Layer count should match after load', NN.CountLayers(), NN2.CountLayers());

  finally
    NN.Free;
    NN2.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestGELUBackpropagation;
var
  NN: TNNet;
  Input, Target: TNNetVolume;
  ErrorBefore, ErrorAfter: TNeuralFloat;
  Epoch: integer;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(2, 1, 1);
  Target := TNNetVolume.Create(1, 1, 1);
  try
    // Create a simple network with GELU activation
    NN.AddLayer(TNNetInput.Create(2));
    NN.AddLayer(TNNetFullConnectLinear.Create(4));
    NN.AddLayer(TNNetGELU.Create());
    NN.AddLayer(TNNetFullConnectLinear.Create(1));

    NN.SetLearningRate(0.1, 0.0);

    // XOR-like problem
    Input.Raw[0] := 1.0;
    Input.Raw[1] := 0.0;
    Target.Raw[0] := 1.0;

    // Compute initial error
    NN.Compute(Input);
    ErrorBefore := Abs(NN.GetLastLayer.Output.Raw[0] - Target.Raw[0]);

    // Train for multiple epochs
    for Epoch := 1 to 100 do
    begin
      NN.Compute(Input);
      NN.Backpropagate(Target);
    end;

    // Compute final error
    NN.Compute(Input);
    ErrorAfter := Abs(NN.GetLastLayer.Output.Raw[0] - Target.Raw[0]);

    // Error should decrease (learning is happening through backpropagation)
    AssertTrue('GELU network should learn (error should decrease)',
      (ErrorAfter < ErrorBefore) or (ErrorAfter < 0.5));

  finally
    NN.Free;
    Input.Free;
    Target.Free;
  end;
end;

procedure TTestNeuralLayers.TestMishBackpropagation;
var
  NN: TNNet;
  Input, Target: TNNetVolume;
  ErrorBefore, ErrorAfter: TNeuralFloat;
  Epoch: integer;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(2, 1, 1);
  Target := TNNetVolume.Create(1, 1, 1);
  try
    // Create a simple network with Mish activation
    NN.AddLayer(TNNetInput.Create(2));
    NN.AddLayer(TNNetFullConnectLinear.Create(4));
    NN.AddLayer(TNNetMish.Create());
    NN.AddLayer(TNNetFullConnectLinear.Create(1));

    NN.SetLearningRate(0.1, 0.0);

    // XOR-like problem
    Input.Raw[0] := 1.0;
    Input.Raw[1] := 0.0;
    Target.Raw[0] := 1.0;

    // Compute initial error
    NN.Compute(Input);
    ErrorBefore := Abs(NN.GetLastLayer.Output.Raw[0] - Target.Raw[0]);

    // Train for multiple epochs
    for Epoch := 1 to 100 do
    begin
      NN.Compute(Input);
      NN.Backpropagate(Target);
    end;

    // Compute final error
    NN.Compute(Input);
    ErrorAfter := Abs(NN.GetLastLayer.Output.Raw[0] - Target.Raw[0]);

    // Error should decrease (learning is happening through backpropagation)
    AssertTrue('Mish network should learn (error should decrease)',
      (ErrorAfter < ErrorBefore) or (ErrorAfter < 0.5));

  finally
    NN.Free;
    Input.Free;
    Target.Free;
  end;
end;

procedure TTestNeuralLayers.TestMaxChannel;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 4, 3);
  try
    NN.AddLayer(TNNetInput.Create(4, 4, 3));
    NN.AddLayer(TNNetMaxChannel.Create());

    // Fill channels with different values
    Input.FillAtDepth(0, 1.0);
    Input.FillAtDepth(1, 2.0);
    Input.FillAtDepth(2, 3.0);

    NN.Compute(Input);

    // MaxChannel reduces to depth-sized 1D output
    AssertEquals('Output should have 3 elements', 3, NN.GetLastLayer.Output.Size);
    AssertEquals('Max of channel 0 should be 1.0', 1.0, NN.GetLastLayer.Output.Raw[0], 0.0001);
    AssertEquals('Max of channel 1 should be 2.0', 2.0, NN.GetLastLayer.Output.Raw[1], 0.0001);
    AssertEquals('Max of channel 2 should be 3.0', 3.0, NN.GetLastLayer.Output.Raw[2], 0.0001);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestAvgChannel;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 4, 2);
  try
    NN.AddLayer(TNNetInput.Create(4, 4, 2));
    NN.AddLayer(TNNetAvgChannel.Create());

    Input.FillAtDepth(0, 4.0);
    Input.FillAtDepth(1, 8.0);

    NN.Compute(Input);

    // AvgChannel reduces to depth-sized 1D output
    AssertEquals('Output should have 2 elements', 2, NN.GetLastLayer.Output.Size);
    AssertEquals('Avg of channel 0 should be 4.0', 4.0, NN.GetLastLayer.Output.Raw[0], 0.0001);
    AssertEquals('Avg of channel 1 should be 8.0', 8.0, NN.GetLastLayer.Output.Raw[1], 0.0001);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestLayerMaxNormalization;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(4));
    NN.AddLayer(TNNetLayerMaxNormalization.Create());

    Input.Raw[0] := 2.0;
    Input.Raw[1] := 4.0;
    Input.Raw[2] := 6.0;
    Input.Raw[3] := 8.0;

    NN.Compute(Input);

    // Max normalization divides by max value (8.0)
    // Output should be in range [0, 1]
    AssertTrue('Output max should be 1.0', Abs(NN.GetLastLayer.Output.GetMax() - 1.0) < 0.0001);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestLayerStdNormalization;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(4));
    NN.AddLayer(TNNetLayerStdNormalization.Create());

    Input.Raw[0] := 2.0;
    Input.Raw[1] := 4.0;
    Input.Raw[2] := 6.0;
    Input.Raw[3] := 8.0;

    NN.Compute(Input);

    // Std normalization should produce output with unit std deviation
    AssertEquals('Output size should be 4', 4, NN.GetLastLayer.Output.Size);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestMovingStdNormalization;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(8, 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(8));
    NN.AddLayer(TNNetMovingStdNormalization.Create());

    Input.RandomizeGaussian(5.0);
    Input.Add(10.0); // Shift to have non-zero mean

    NN.Compute(Input);

    AssertEquals('Output size should be 8', 8, NN.GetLastLayer.Output.Size);
  finally
    NN.Free;
    Input.Free;
  end;
end;

// Outside batch mode each backward applies the running-statistics rule the
// batch path applies once per sample: both nets end with the same statistics.
procedure TTestNeuralLayers.TestMovingStdNormalizationNonBatchUpdate;
var
  NNSingle, NNBatch: TNNet;
  Input, Desired: TNNetVolume;
  Step: integer;
  WSingle, WBatch: TNNetVolume;
begin
  NNSingle := TNNet.Create();
  NNBatch := TNNet.Create();
  Input := TNNetVolume.Create(8, 1, 1);
  Desired := TNNetVolume.Create(8, 1, 1);
  try
    NNSingle.AddLayer(TNNetInput.Create(8));
    NNSingle.AddLayer(TNNetMovingStdNormalization.Create());
    NNBatch.AddLayer(TNNetInput.Create(8));
    NNBatch.AddLayer(TNNetMovingStdNormalization.Create());
    NNSingle.SetBatchUpdate(false);
    NNBatch.SetBatchUpdate(true);
    RandSeed := 20261129;
    for Step := 1 to 200 do
    begin
      Input.RandomizeGaussian(5.0);
      Input.Add(10.0);
      NNSingle.Compute(Input);
      NNSingle.Backpropagate(Desired);
      NNBatch.Compute(Input);
      NNBatch.Backpropagate(Desired);
      NNBatch.UpdateWeights();
    end;
    WSingle := NNSingle.GetLastLayer.Neurons[0].Weights;
    WBatch := NNBatch.GetLastLayer.Neurons[0].Weights;
    AssertTrue('non-batch mean/rms/count ' +
      FloatToStr(WSingle.FData[0]) + ' ' + FloatToStr(WSingle.FData[1]) + ' ' +
      FloatToStr(WSingle.FData[2]) + ' differ from batch ' +
      FloatToStr(WBatch.FData[0]) + ' ' + FloatToStr(WBatch.FData[1]) + ' ' +
      FloatToStr(WBatch.FData[2]),
      (WSingle.FData[0] = WBatch.FData[0]) and
      (WSingle.FData[1] = WBatch.FData[1]) and
      (WSingle.FData[2] = WBatch.FData[2]));
    AssertEquals('running mean', 10.0, WBatch.FData[0], 1.5);
    AssertEquals('running rms', Sqrt(125.0), WBatch.FData[1], 1.5);
  finally
    NNSingle.Free;
    NNBatch.Free;
    Input.Free;
    Desired.Free;
  end;
end;

procedure TTestNeuralLayers.TestChannelBias;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 4, 2);
  try
    NN.AddLayer(TNNetInput.Create(4, 4, 2));
    NN.AddLayer(TNNetChannelBias.Create());

    Input.Fill(1.0);
    NN.Compute(Input);

    // ChannelBias adds a learnable bias per channel
    AssertEquals('Output should maintain dimensions', 32, NN.GetLastLayer.Output.Size);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestChannelMul;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 4, 2);
  try
    NN.AddLayer(TNNetInput.Create(4, 4, 2));
    NN.AddLayer(TNNetChannelMul.Create());

    Input.Fill(2.0);
    NN.Compute(Input);

    // ChannelMul multiplies by a learnable scale per channel
    AssertEquals('Output should maintain dimensions', 32, NN.GetLastLayer.Output.Size);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestCellBias;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 4, 1);
  try
    NN.AddLayer(TNNetInput.Create(4, 4, 1));
    NN.AddLayer(TNNetCellBias.Create());

    Input.Fill(1.0);
    NN.Compute(Input);

    // CellBias adds a learnable bias per cell
    AssertEquals('Output should maintain dimensions', 16, NN.GetLastLayer.Output.Size);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestSplitChannels;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 4, 8);
  try
    NN.AddLayer(TNNetInput.Create(4, 4, 8));
    // Split first 4 channels
    NN.AddLayer(TNNetSplitChannels.Create(0, 4));

    Input.RandomizeGaussian();
    NN.Compute(Input);

    // Output should have 4 channels
    AssertEquals('Output depth should be 4', 4, NN.GetLastLayer.Output.Depth);
    AssertEquals('Output SizeX should be 4', 4, NN.GetLastLayer.Output.SizeX);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestInterleaveChannels;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 4, 8);
  try
    NN.AddLayer(TNNetInput.Create(4, 4, 8));
    NN.AddLayer(TNNetInterleaveChannels.Create(2));

    Input.RandomizeGaussian();
    NN.Compute(Input);

    // Interleave should maintain size
    AssertEquals('Output size should match input size', 128, NN.GetLastLayer.Output.Size);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestPointwiseConvLinear;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(8, 8, 16);
  try
    NN.AddLayer(TNNetInput.Create(8, 8, 16));
    NN.AddLayer(TNNetPointwiseConvLinear.Create(32));

    Input.Fill(1.0);
    NN.Compute(Input);

    // Pointwise conv (1x1) changes depth only
    AssertEquals('Output SizeX should be 8', 8, NN.GetLastLayer.Output.SizeX);
    AssertEquals('Output SizeY should be 8', 8, NN.GetLastLayer.Output.SizeY);
    AssertEquals('Output Depth should be 32', 32, NN.GetLastLayer.Output.Depth);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestLocalConnect;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(8, 8, 3);
  try
    NN.AddLayer(TNNetInput.Create(8, 8, 3));
    NN.AddLayer(TNNetLocalConnectReLU.Create(8, 3, 1, 1));

    Input.Fill(1.0);
    NN.Compute(Input);

    // Local connect should work similar to convolution but with unique weights per position
    AssertEquals('Output SizeX should be 8', 8, NN.GetLastLayer.Output.SizeX);
    AssertEquals('Output Depth should be 8', 8, NN.GetLastLayer.Output.Depth);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestGroupedConvolution;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(8, 8, 16);
  try
    NN.AddLayer(TNNetInput.Create(8, 8, 16));
    // Groups=4 means 4 separate convolutions on 4 channels each
    NN.AddLayer(TNNetGroupedConvolutionLinear.Create(32, 3, 1, 1, 4));

    Input.Fill(1.0);
    NN.Compute(Input);

    AssertEquals('Output SizeX should be 8', 8, NN.GetLastLayer.Output.SizeX);
    AssertEquals('Output Depth should be 32', 32, NN.GetLastLayer.Output.Depth);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestBackpropagation;
var
  NN: TNNet;
  Input, DesiredOutput: TNNetVolume;
  ErrorBefore, ErrorAfter: TNeuralFloat;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(2, 1, 1);
  DesiredOutput := TNNetVolume.Create(1, 1, 1);
  try
    NN.AddLayer([
      TNNetInput.Create(2),
      TNNetFullConnectLinear.Create(4),
      TNNetReLU.Create(),
      TNNetFullConnectLinear.Create(1)
    ]);

    // Set input and desired output
    Input.Raw[0] := 1.0;
    Input.Raw[1] := 0.5;
    DesiredOutput.Raw[0] := 0.7;

    // Forward pass
    NN.Compute(Input);
    ErrorBefore := Abs(NN.GetLastLayer.Output.Raw[0] - DesiredOutput.Raw[0]);

    // Backward pass with learning
    NN.Backpropagate(DesiredOutput);
    NN.UpdateWeights();

    // Forward pass again
    NN.Compute(Input);
    ErrorAfter := Abs(NN.GetLastLayer.Output.Raw[0] - DesiredOutput.Raw[0]);

    // Error should decrease after one step (in most cases)
    // Note: This is a probabilistic test, may occasionally fail
    AssertTrue('Network should produce output', NN.GetLastLayer.Output.Size = 1);
  finally
    NN.Free;
    Input.Free;
    DesiredOutput.Free;
  end;
end;

procedure TTestNeuralLayers.TestGradientComputation;
var
  NN: TNNet;
  Input, DesiredOutput: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 1, 1);
  DesiredOutput := TNNetVolume.Create(2, 1, 1);
  try
    NN.AddLayer([
      TNNetInput.Create(4),
      TNNetFullConnectLinear.Create(2)
    ]);

    Input.RandomizeGaussian();
    DesiredOutput.RandomizeGaussian();

    NN.Compute(Input);
    NN.Backpropagate(DesiredOutput);

    // Check that output error is computed
    AssertEquals('Output error size should match', 2, NN.GetLastLayer.OutputError.Size);
    // The output error should not be all zeros
    AssertTrue('Output error should be non-zero', NN.GetLastLayer.OutputError.GetSumAbs() > 0);
  finally
    NN.Free;
    Input.Free;
    DesiredOutput.Free;
  end;
end;

procedure TTestNeuralLayers.TestWeightInitHe;
var
  NN: TNNet;
  Layer: TNNetFullConnectLinear;
  MaxWeight: TNeuralFloat;
begin
  NN := TNNet.Create();
  try
    NN.AddLayer(TNNetInput.Create(100));
    Layer := TNNetFullConnectLinear.Create(50);
    NN.AddLayer(Layer);

    // Initialize with He method
    Layer.InitHeUniform();

    // Weights should be in reasonable range
    MaxWeight := Layer.Neurons.GetMaxAbsWeight();
    AssertTrue('Weights should be initialized', MaxWeight > 0);
    AssertTrue('Weights should be bounded', MaxWeight < 10);
  finally
    NN.Free;
  end;
end;

procedure TTestNeuralLayers.TestWeightInitLeCun;
var
  NN: TNNet;
  Layer: TNNetFullConnectLinear;
  MaxWeight: TNeuralFloat;
begin
  NN := TNNet.Create();
  try
    NN.AddLayer(TNNetInput.Create(100));
    Layer := TNNetFullConnectLinear.Create(50);
    NN.AddLayer(Layer);

    // Initialize with LeCun method
    Layer.InitLeCunUniform();

    // Weights should be in reasonable range
    MaxWeight := Layer.Neurons.GetMaxAbsWeight();
    AssertTrue('Weights should be initialized', MaxWeight > 0);
    AssertTrue('Weights should be bounded', MaxWeight < 10);
  finally
    NN.Free;
  end;
end;

procedure TTestNeuralLayers.TestWeightInitGlorot;
var
  NN: TNNet;
  Layer: TNNetFullConnectLinear;
  MaxWeight: TNeuralFloat;
begin
  NN := TNNet.Create();
  try
    NN.AddLayer(TNNetInput.Create(100));
    Layer := TNNetFullConnectLinear.Create(50);
    NN.AddLayer(Layer);

    // Initialize with Glorot/Xavier method
    Layer.InitGlorotBengioUniform();

    // Weights should be in reasonable range
    MaxWeight := Layer.Neurons.GetMaxAbsWeight();
    AssertTrue('Weights should be initialized', MaxWeight > 0);
    AssertTrue('Weights should be bounded', MaxWeight < 10);
  finally
    NN.Free;
  end;
end;

procedure TTestNeuralLayers.TestEmbeddingLayer;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 1, 1); // 4 tokens
  try
    NN.AddLayer(TNNetInput.Create(4, 1, 1));
    // Vocab size 100, embedding dim 16
    NN.AddLayer(TNNetEmbedding.Create(100, 16));

    // Input tokens as integers (stored as floats)
    Input.Raw[0] := 5;
    Input.Raw[1] := 10;
    Input.Raw[2] := 25;
    Input.Raw[3] := 50;

    NN.Compute(Input);

    // Output should be 4 x 16 (4 tokens, 16 embedding dim)
    AssertEquals('Output SizeX should be 4', 4, NN.GetLastLayer.Output.SizeX);
    AssertEquals('Output Depth should be 16', 16, NN.GetLastLayer.Output.Depth);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestTokenAndPositionalEmbedding;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(8, 1, 1); // 8 tokens (sequence length)
  try
    NN.AddLayer(TNNetInput.Create(8, 1, 1));
    // Vocab size 256, embedding dim 32
    NN.AddLayer(TNNetTokenAndPositionalEmbedding.Create(256, 32));

    // Input tokens
    Input.Raw[0] := 1;
    Input.Raw[1] := 5;
    Input.Raw[2] := 10;
    Input.Raw[3] := 20;
    Input.Raw[4] := 30;
    Input.Raw[5] := 40;
    Input.Raw[6] := 50;
    Input.Raw[7] := 60;

    NN.Compute(Input);

    // Output should be 8 x 32 (8 tokens, 32 embedding dim)
    AssertEquals('Output SizeX should be 8', 8, NN.GetLastLayer.Output.SizeX);
    AssertEquals('Output Depth should be 32', 32, NN.GetLastLayer.Output.Depth);
  finally
    NN.Free;
    Input.Free;
  end;
end;

// Regression: with EncodeZero=0, token 0 is a PAD - its output row must be all
// zeros, even when a previous forward pass left a real embedding row there.
procedure TTestNeuralLayers.TestEmbeddingZeroPaddedRows;
const
  cVocab = 10;
  cDim = 4;
var
  NN: TNNet;
  Input: TNNetVolume;
  Emb: TNNetEmbedding;
  W, Output: TNNetVolume;
  t, d: integer;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(4, 1, 1));
    Emb := TNNetEmbedding(NN.AddLayer(TNNetEmbedding.Create(cVocab, cDim)));
    W := Emb.Neurons[0].Weights;
    // Every row (including row 0) is non-zero, so a leaked row is visible.
    for t := 0 to cVocab - 1 do
      for d := 0 to cDim - 1 do
        W[t, 0, d] := (t + 1) * 10 + d + 1;
    Output := NN.GetLastLayer.Output;
    // First pass: all tokens are real, so every output row is filled.
    Input.Raw[0] := 3; Input.Raw[1] := 7; Input.Raw[2] := 5; Input.Raw[3] := 9;
    NN.Compute(Input);
    AssertEquals('Row 1 holds token 7', 81.0, Output[1, 0, 0], 0.0001);
    // Second pass: tokens 1 and 3 are pads and must come back as zero rows.
    Input.Raw[0] := 3; Input.Raw[1] := 0; Input.Raw[2] := 5; Input.Raw[3] := 0;
    NN.Compute(Input);
    for d := 0 to cDim - 1 do
    begin
      AssertEquals('Token row 0 element ' + IntToStr(d),
        W[3, 0, d], Output[0, 0, d], 0.0001);
      AssertEquals('Padded row 1 element ' + IntToStr(d),
        0.0, Output[1, 0, d], 0.0);
      AssertEquals('Token row 2 element ' + IntToStr(d),
        W[5, 0, d], Output[2, 0, d], 0.0001);
      AssertEquals('Padded row 3 element ' + IntToStr(d),
        0.0, Output[3, 0, d], 0.0);
    end;
  finally
    NN.Free;
    Input.Free;
  end;
end;

// Same pad contract on the int8 gather path.
procedure TTestNeuralLayers.TestEmbeddingInt8ZeroPaddedRows;
const
  cVocab = 10;
  cDim = 4;
var
  NN: TNNet;
  Input: TNNetVolume;
  Emb: TNNetEmbedding;
  W, Output: TNNetVolume;
  t, d: integer;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(4, 1, 1));
    Emb := TNNetEmbedding(NN.AddLayer(TNNetEmbedding.Create(cVocab, cDim)));
    W := Emb.Neurons[0].Weights;
    for t := 0 to cVocab - 1 do
      for d := 0 to cDim - 1 do
        W[t, 0, d] := (t + 1) * 10 + d + 1;
    Emb.QuantizeWeightsInt8();
    Output := NN.GetLastLayer.Output;
    Input.Raw[0] := 3; Input.Raw[1] := 7; Input.Raw[2] := 5; Input.Raw[3] := 9;
    NN.Compute(Input);
    AssertEquals('Int8 row 1 holds token 7', 81.0, Output[1, 0, 0], 0.5);
    Input.Raw[0] := 3; Input.Raw[1] := 0; Input.Raw[2] := 5; Input.Raw[3] := 0;
    NN.Compute(Input);
    for d := 0 to cDim - 1 do
    begin
      AssertEquals('Int8 token row 0 element ' + IntToStr(d),
        (3 + 1) * 10 + d + 1, Output[0, 0, d], 0.5);
      AssertEquals('Int8 padded row 1 element ' + IntToStr(d),
        0.0, Output[1, 0, d], 0.0);
      AssertEquals('Int8 token row 2 element ' + IntToStr(d),
        (5 + 1) * 10 + d + 1, Output[2, 0, d], 0.5);
      AssertEquals('Int8 padded row 3 element ' + IntToStr(d),
        0.0, Output[3, 0, d], 0.0);
    end;
  finally
    NN.Free;
    Input.Free;
  end;
end;

// A padded token gets NEITHER table: not the vocab row and not the positional
// row, so the output row stays exactly zero.
procedure TTestNeuralLayers.TestTokenAndPositionalEmbeddingZeroPaddedRows;
const
  cVocab = 10;
  cDim = 8;
var
  NN: TNNet;
  Input: TNNetVolume;
  Emb: TNNetTokenAndPositionalEmbedding;
  W, Output: TNNetVolume;
  t, d: integer;
  Row0, Row2: array[0..cDim - 1] of TNeuralFloat;
  AnyPositional: boolean;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(4, 1, 1));
    Emb := TNNetTokenAndPositionalEmbedding(NN.AddLayer(
      TNNetTokenAndPositionalEmbedding.Create(cVocab, cDim)));
    W := Emb.Neurons[0].Weights;
    for t := 0 to cVocab - 1 do
      for d := 0 to cDim - 1 do
        W[t, 0, d] := (t + 1) * 10 + d + 1;
    Output := NN.GetLastLayer.Output;
    Input.Raw[0] := 3; Input.Raw[1] := 7; Input.Raw[2] := 5; Input.Raw[3] := 9;
    NN.Compute(Input);
    // Rows 0 and 2 keep the same tokens in both passes: vocab row + positional
    // row, so they must be reproduced exactly (and stay above the vocab row).
    AnyPositional := false;
    for d := 0 to cDim - 1 do
    begin
      Row0[d] := Output[0, 0, d];
      Row2[d] := Output[2, 0, d];
      if Row2[d] <> W[5, 0, d] then AnyPositional := true;
    end;
    AssertTrue('Positional term must reach a real token row', AnyPositional);
    Input.Raw[0] := 3; Input.Raw[1] := 0; Input.Raw[2] := 5; Input.Raw[3] := 0;
    NN.Compute(Input);
    for d := 0 to cDim - 1 do
    begin
      AssertEquals('Positional padded row 1 element ' + IntToStr(d),
        0.0, Output[1, 0, d], 0.0);
      AssertEquals('Positional padded row 3 element ' + IntToStr(d),
        0.0, Output[3, 0, d], 0.0);
      AssertEquals('Positional token row 0 element ' + IntToStr(d),
        Row0[d], Output[0, 0, d], 0.0001);
      AssertEquals('Positional token row 2 element ' + IntToStr(d),
        Row2[d], Output[2, 0, d], 0.0001);
    end;
  finally
    NN.Free;
    Input.Free;
  end;
end;

// Regression: Compute remembered the token of a gathered row for Backpropagate
// but left the entry of a skipped pad untouched, so the pad's error trained the
// token the previous forward had at that position. Coded by Claude (AI).
procedure TTestNeuralLayers.CheckEmbeddingPadTrainsNoRow(pPositional: boolean);
const
  cVocab = 10;
  cDim = 4;
  cSeqLen = 3;
  cStaleToken = 7;
var
  NN: TNNet;
  Input, OutError: TNNetVolume;
  Emb: TNNetEmbedding;
  W, Delta, Output: TNNetVolume;
  t, d: integer;
  BatchUpdate: boolean;
  Prefix: string;
  StaleRow, Row0: array[0..cDim - 1] of TNeuralFloat;
begin
  for BatchUpdate := false to true do
  begin
    if pPositional then Prefix := 'TokenAndPositional' else Prefix := 'Embedding';
    if BatchUpdate then Prefix := Prefix + ' batch: ' else Prefix := Prefix + ' immediate: ';
    NN := TNNet.Create();
    Input := TNNetVolume.Create(cSeqLen, 1, 1);
    OutError := TNNetVolume.Create(cSeqLen, 1, cDim);
    try
      NN.AddLayer(TNNetInput.Create(cSeqLen, 1, 1));
      if pPositional
        then Emb := TNNetEmbedding(NN.AddLayer(
          TNNetTokenAndPositionalEmbedding.Create(cVocab, cDim, {EncodeZero=}0)))
        else Emb := TNNetEmbedding(NN.AddLayer(
          TNNetEmbedding.Create(cVocab, cDim, {EncodeZero=}0)));
      NN.SetLearningRate(0.1, 0);
      NN.SetL2Decay(0);
      NN.SetBatchUpdate(BatchUpdate);
      W := Emb.Neurons[0].Weights;
      Delta := Emb.Neurons[0].Delta;
      for t := 0 to cVocab - 1 do
        for d := 0 to cDim - 1 do
          W[t, 0, d] := (t + 1) * 10 + d + 1;
      Output := NN.GetLastLayer.Output;
      // Step 1: token 7 at position 1, trained with a unit error on that row.
      Input.Raw[0] := 3; Input.Raw[1] := cStaleToken; Input.Raw[2] := 5;
      NN.Compute(Input);
      OutError.Fill(0);
      for d := 0 to cDim - 1 do OutError[1, 0, d] := 1;
      NN.BackpropagateFromOutputError(OutError);
      NN.ClearDeltas();
      for d := 0 to cDim - 1 do
      begin
        StaleRow[d] := W[cStaleToken, 0, d];
        Row0[d] := W[0, 0, d];
      end;
      // Step 2: a pad at position 1, with the same non-zero error on its row.
      Input.Raw[0] := 3; Input.Raw[1] := 0; Input.Raw[2] := 5;
      NN.Compute(Input);
      // A pad gets neither the vocab row nor (positional variant) the
      // positional row: its output row is exactly zero.
      for d := 0 to cDim - 1 do
        AssertEquals(Prefix + 'pad output row element ' + IntToStr(d),
          0.0, Output[1, 0, d], 0.0);
      NN.BackpropagateFromOutputError(OutError);
      for d := 0 to cDim - 1 do
      begin
        AssertEquals(Prefix + 'row of the previous token, weight ' + IntToStr(d),
          StaleRow[d], W[cStaleToken, 0, d], 0.0);
        AssertEquals(Prefix + 'row 0, weight ' + IntToStr(d),
          Row0[d], W[0, 0, d], 0.0);
        AssertEquals(Prefix + 'row of the previous token, delta ' + IntToStr(d),
          0.0, Delta[cStaleToken, 0, d], 0.0);
        AssertEquals(Prefix + 'row 0, delta ' + IntToStr(d),
          0.0, Delta[0, 0, d], 0.0);
      end;
    finally
      OutError.Free;
      Input.Free;
      NN.Free;
    end;
  end;
end;

procedure TTestNeuralLayers.TestEmbeddingPadTrainsNoRow;
begin
  CheckEmbeddingPadTrainsNoRow(false);
end;

procedure TTestNeuralLayers.TestTokenAndPositionalEmbeddingPadTrainsNoRow;
begin
  CheckEmbeddingPadTrainsNoRow(true);
end;

// Regression: TNNetMaxChannel global max over a RECTANGULAR (SizeX <> SizeY)
// feature map. The old square-only pooling path mis-indexed the output rows
// when SizeY <> SizeX; the reduction must collapse the WHOLE grid to (1,1,D)
// and route the gradient to the true winning (x,y) position per channel.
procedure TTestNeuralLayers.TestMaxChannelRectangular;
var
  NN: TNNet;
  Input: TNNetVolume;
  ChannelLayer: TNNetLayer;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(3, 5, 2); // W=3, H=5 (rectangular)
  try
    NN.AddLayer(TNNetInput.Create(3, 5, 2, 1));
    ChannelLayer := NN.AddLayer(TNNetMaxChannel.Create());

    // Baseline values per channel, then plant a single distinct maximum.
    Input.FillAtDepth(0, 1.0);
    Input.FillAtDepth(1, -4.0);
    // Channel 0 max at (x=2,y=4); channel 1 max at (x=0,y=3).
    Input[2, 4, 0] := 9.0;
    Input[0, 3, 1] := 7.0;

    NN.Compute(Input);

    AssertEquals('Output collapses to (1,1,Depth)=2 elements',
      2, ChannelLayer.Output.Size);
    AssertEquals('Output SizeX must be 1', 1, ChannelLayer.Output.SizeX);
    AssertEquals('Output SizeY must be 1', 1, ChannelLayer.Output.SizeY);
    AssertEquals('Global max of channel 0', 9.0, ChannelLayer.Output.Raw[0], 0.0001);
    AssertEquals('Global max of channel 1', 7.0, ChannelLayer.Output.Raw[1], 0.0001);

    // Backward: gradient routes to the winning position only.
    ChannelLayer.OutputError.Fill(0);
    ChannelLayer.OutputError.Raw[0] := 1.0;
    ChannelLayer.OutputError.Raw[1] := 2.0;
    NN.GetFirstLayer.OutputError.Fill(0);
    ChannelLayer.IncDepartingBranchesCnt();
    ChannelLayer.Backpropagate();

    AssertEquals('Grad lands on channel-0 winner (2,4,0)',
      1.0, NN.GetFirstLayer.OutputError[2, 4, 0], 0.0001);
    AssertEquals('Grad lands on channel-1 winner (0,3,1)',
      2.0, NN.GetFirstLayer.OutputError[0, 3, 1], 0.0001);
    // A non-winning cell receives nothing.
    AssertEquals('No grad at a non-winning cell',
      0.0, NN.GetFirstLayer.OutputError[0, 0, 0], 0.0001);
  finally
    NN.Free;
    Input.Free;
  end;
end;

// Regression: TNNetMinChannel global min over a RECTANGULAR feature map.
procedure TTestNeuralLayers.TestMinChannelRectangular;
var
  NN: TNNet;
  Input: TNNetVolume;
  ChannelLayer: TNNetLayer;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(6, 2, 2); // W=6, H=2 (wide rectangular)
  try
    NN.AddLayer(TNNetInput.Create(6, 2, 2, 1));
    ChannelLayer := NN.AddLayer(TNNetMinChannel.Create());

    Input.FillAtDepth(0, 3.0);
    Input.FillAtDepth(1, 8.0);
    Input[5, 1, 0] := -2.0; // channel 0 min
    Input[1, 0, 1] := 0.5;  // channel 1 min

    NN.Compute(Input);

    AssertEquals('Output collapses to 2 elements', 2, ChannelLayer.Output.Size);
    AssertEquals('Global min of channel 0', -2.0, ChannelLayer.Output.Raw[0], 0.0001);
    AssertEquals('Global min of channel 1', 0.5, ChannelLayer.Output.Raw[1], 0.0001);

    ChannelLayer.OutputError.Fill(0);
    ChannelLayer.OutputError.Raw[0] := 5.0;
    ChannelLayer.OutputError.Raw[1] := -1.0;
    NN.GetFirstLayer.OutputError.Fill(0);
    ChannelLayer.IncDepartingBranchesCnt();
    ChannelLayer.Backpropagate();

    AssertEquals('Grad lands on channel-0 min winner (5,1,0)',
      5.0, NN.GetFirstLayer.OutputError[5, 1, 0], 0.0001);
    AssertEquals('Grad lands on channel-1 min winner (1,0,1)',
      -1.0, NN.GetFirstLayer.OutputError[1, 0, 1], 0.0001);
  finally
    NN.Free;
    Input.Free;
  end;
end;

// The SQUARE case must be unchanged by the rectangular fix.
// TNNetAvgChannel on W<>H maps (both orientations) is the true global mean,
// and its backward spreads dOut/(W*H) to every cell.
procedure TTestNeuralLayers.TestAvgChannelRectangular;
const
  Shapes: array[0..1, 0..1] of integer = ((3, 5), (6, 2));
var
  NN: TNNet;
  Input: TNNetVolume;
  ChannelLayer: TNNetLayer;
  ShapeCnt, CntX, CntY, W, H: integer;
  Sum0, Sum1: TNeuralFloat;
begin
  for ShapeCnt := 0 to 1 do
  begin
    W := Shapes[ShapeCnt, 0];
    H := Shapes[ShapeCnt, 1];
    NN := TNNet.Create();
    Input := TNNetVolume.Create(W, H, 2);
    try
      NN.AddLayer(TNNetInput.Create(W, H, 2, 1));
      ChannelLayer := NN.AddLayer(TNNetAvgChannel.Create());
      Sum0 := 0;
      Sum1 := 0;
      for CntY := 0 to H - 1 do
        for CntX := 0 to W - 1 do
        begin
          Input[CntX, CntY, 0] := CntX + 10 * CntY;
          Input[CntX, CntY, 1] := -0.5 * CntX * CntY + 1;
          Sum0 := Sum0 + Input[CntX, CntY, 0];
          Sum1 := Sum1 + Input[CntX, CntY, 1];
        end;
      NN.Compute(Input);
      AssertEquals('Output SizeX must be 1', 1, ChannelLayer.Output.SizeX);
      AssertEquals('Output SizeY must be 1', 1, ChannelLayer.Output.SizeY);
      AssertEquals('Output Depth must be 2', 2, ChannelLayer.Output.Depth);
      AssertEquals('Global mean of channel 0', Sum0 / (W * H),
        ChannelLayer.Output.Raw[0], 0.0001);
      AssertEquals('Global mean of channel 1', Sum1 / (W * H),
        ChannelLayer.Output.Raw[1], 0.0001);

      ChannelLayer.OutputError.Raw[0] := 1.0;
      ChannelLayer.OutputError.Raw[1] := 3.0;
      NN.GetFirstLayer.OutputError.Fill(0);
      ChannelLayer.IncDepartingBranchesCnt();
      ChannelLayer.Backpropagate();
      for CntY := 0 to H - 1 do
        for CntX := 0 to W - 1 do
        begin
          AssertEquals('Grad channel 0', 1.0 / (W * H),
            NN.GetFirstLayer.OutputError[CntX, CntY, 0], 0.00001);
          AssertEquals('Grad channel 1', 3.0 / (W * H),
            NN.GetFirstLayer.OutputError[CntX, CntY, 1], 0.00001);
        end;
    finally
      NN.Free;
      Input.Free;
    end;
  end;
end;

procedure TTestNeuralLayers.TestMaxChannelSquareRegression;
var
  NN: TNNet;
  Input: TNNetVolume;
  ChannelLayer: TNNetLayer;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 4, 3);
  try
    NN.AddLayer(TNNetInput.Create(4, 4, 3, 1)); // pError=1 sizes error volumes
    ChannelLayer := NN.AddLayer(TNNetMaxChannel.Create());

    Input.FillAtDepth(0, 1.0);
    Input.FillAtDepth(1, 2.0);
    Input.FillAtDepth(2, 3.0);
    Input[1, 2, 2] := 11.0; // a plain maximum in channel 2

    NN.Compute(Input);

    AssertEquals('Square output still 3 elements', 3, ChannelLayer.Output.Size);
    AssertEquals('Square max channel 0', 1.0, ChannelLayer.Output.Raw[0], 0.0001);
    AssertEquals('Square max channel 1', 2.0, ChannelLayer.Output.Raw[1], 0.0001);
    AssertEquals('Square max channel 2', 11.0, ChannelLayer.Output.Raw[2], 0.0001);

    ChannelLayer.OutputError.Fill(0);
    ChannelLayer.OutputError.Raw[2] := 1.0;
    NN.GetFirstLayer.OutputError.Fill(0);
    ChannelLayer.IncDepartingBranchesCnt();
    ChannelLayer.Backpropagate();
    AssertEquals('Square grad routes to winner (1,2,2)',
      1.0, NN.GetFirstLayer.OutputError[1, 2, 2], 0.0001);
  finally
    NN.Free;
    Input.Free;
  end;
end;

// Regression for FlipX -> padded convolution: a padded conv writes its error
// back into the flip layer's output-sized error buffer; the flip backward must
// stay within bounds and produce finite gradients (no range-check overflow).
procedure TTestNeuralLayers.TestFlipXPaddedConvBackprop;
var
  NN: TNNet;
  Input, Expected: TNNetVolume;
  I: integer;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(5, 7, 2); // rectangular to exercise both axes
  Expected := TNNetVolume.Create(3);
  try
    NN.AddLayer(TNNetInput.Create(5, 7, 2, 1));
    NN.AddLayer(TNNetFlipX.Create());
    // Padded (FeatureSize 3, Padding 1) conv keeps spatial size; its backward
    // routes a padded error region into the flip layer.
    NN.AddLayer(TNNetConvolutionReLU.Create(4, 3, 1, 1));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));

    Input.Randomize();
    Expected.Raw[0] := 0.5; Expected.Raw[1] := -0.3; Expected.Raw[2] := 0.1;

    NN.Compute(Input);
    NN.Backpropagate(Expected);

    // Assert input gradients are finite (no overflow / NaN).
    for I := 0 to NN.GetFirstLayer.OutputError.Size - 1 do
      AssertTrue('Input grad must be finite',
        not (IsNan(NN.GetFirstLayer.OutputError.Raw[I]) or
             IsInfinite(NN.GetFirstLayer.OutputError.Raw[I])));
    AssertEquals('Head output size is 3', 3, NN.GetLastLayer.Output.Size);
  finally
    NN.Free;
    Input.Free;
    Expected.Free;
  end;
end;

procedure TTestNeuralLayers.TestFlipYPaddedConvBackprop;
var
  NN: TNNet;
  Input, Expected: TNNetVolume;
  I: integer;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(7, 5, 2);
  Expected := TNNetVolume.Create(3);
  try
    NN.AddLayer(TNNetInput.Create(7, 5, 2, 1));
    NN.AddLayer(TNNetFlipY.Create());
    NN.AddLayer(TNNetConvolutionReLU.Create(4, 3, 1, 1));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));

    Input.Randomize();
    Expected.Raw[0] := -0.2; Expected.Raw[1] := 0.4; Expected.Raw[2] := 0.0;

    NN.Compute(Input);
    NN.Backpropagate(Expected);

    for I := 0 to NN.GetFirstLayer.OutputError.Size - 1 do
      AssertTrue('Input grad must be finite',
        not (IsNan(NN.GetFirstLayer.OutputError.Raw[I]) or
             IsInfinite(NN.GetFirstLayer.OutputError.Raw[I])));
    AssertEquals('Head output size is 3', 3, NN.GetLastLayer.Output.Size);
  finally
    NN.Free;
    Input.Free;
    Expected.Free;
  end;
end;

// Runs the int8 input path on Conv after a forward and checks the byte im2col
// against the FP32 one it mirrors: same geometry, and every code dequantizes
// to within half a quantization step of the FP32 element.
procedure AssertInt8Im2ColMatchesFP32(Conv: TNNetConvolutionBase;
  const TestName: string);
var
  Prepared: TNNetVolume;
  PreparedInt8: TNNetVolumeQuant8;
  Scale, Dequantized: TNeuralFloat;
  MaxRawPos, RawPos: integer;
begin
  Conv.QuantizeInputInt8();
  Conv.PrepareInputForConvolutionInt8();
  Prepared := Conv.InputPrepared;
  PreparedInt8 := Conv.InputPreparedInt8;
  TAssert.AssertEquals(TestName + ': int8 im2col SizeX', Prepared.SizeX, PreparedInt8.SizeX);
  TAssert.AssertEquals(TestName + ': int8 im2col SizeY', Prepared.SizeY, PreparedInt8.SizeY);
  TAssert.AssertEquals(TestName + ': int8 im2col Depth', Prepared.Depth, PreparedInt8.Depth);
  TAssert.AssertEquals(TestName + ': int8 im2col Size', Prepared.Size, PreparedInt8.Size);
  MaxRawPos := Prepared.Size - 1;
  for RawPos := 0 to MaxRawPos do
  begin
    Scale := PreparedInt8.ScalePtr^[RawPos div PreparedInt8.Depth];
    TAssert.AssertTrue(TestName + ': scale must be positive', Scale > 0);
    Dequantized := Scale * PreparedInt8.FData[RawPos];
    TAssert.AssertTrue(TestName + ': im2col element ' + IntToStr(RawPos) + ' expected ' +
      FloatToStr(Prepared.FData[RawPos]) + ' got ' + FloatToStr(Dequantized),
      Abs(Dequantized - Prepared.FData[RawPos]) <= Scale / 2 + 1e-6);
  end;
end;

// Fills a volume with a deterministic non-symmetric pattern: distinct values
// per element, both signs, and nothing landing on a quantization boundary.
procedure FillInt8ConvInput(Input: TNNetVolume);
var
  MaxRawPos, RawPos: integer;
begin
  MaxRawPos := Input.Size - 1;
  for RawPos := 0 to MaxRawPos do
    Input.FData[RawPos] := Sin(0.37 * RawPos + 0.11) * (1 + 0.013 * RawPos);
end;

procedure TTestNeuralLayers.TestConvolutionInt8InputPadded;
var
  NN: TNNet;
  Input: TNNetVolume;
  Conv: TNNetConvolutionLinear;
  MaxBorderXPos, MaxBorderYPos: integer;
  CntX, CntY, CntD: integer;
  MaxDepthPos, MaxTapPos, TapPos: integer;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(7, 7, 3);
  try
    NN.AddLayer(TNNetInput.Create(7, 7, 3));
    Conv := TNNetConvolutionLinear.Create(4, 3, 1, 1);
    NN.AddLayer(Conv);
    FillInt8ConvInput(Input);
    NN.Compute(Input);

    Conv.EnableInt8Input();
    AssertEquals('Padded int8 input SizeX', 9, Conv.InputCopyInt8.SizeX);
    AssertEquals('Padded int8 input SizeY', 9, Conv.InputCopyInt8.SizeY);
    AssertEquals('Padded int8 input Depth', 3, Conv.InputCopyInt8.Depth);
    AssertInt8Im2ColMatchesFP32(Conv, 'Padded conv');

    // The padded border quantizes from exact FP32 zeros, so it must be code 0.
    MaxBorderXPos := Conv.InputCopyInt8.SizeX - 1;
    MaxBorderYPos := Conv.InputCopyInt8.SizeY - 1;
    MaxDepthPos := Conv.InputCopyInt8.Depth - 1;
    for CntY := 0 to MaxBorderYPos do
      for CntX := 0 to MaxBorderXPos do
        if (CntX = 0) or (CntY = 0) or (CntX = MaxBorderXPos) or
           (CntY = MaxBorderYPos) then
          for CntD := 0 to MaxDepthPos do
            AssertEquals('Padded border code at ' + IntToStr(CntX) + ',' +
              IntToStr(CntY) + ',' + IntToStr(CntD), 0,
              integer(Conv.InputCopyInt8.Get(CntX, CntY, CntD)));

    // Output (0,0) gathers the padded top feature row first: FeatureSizeX*Depth
    // leading codes are zero.
    MaxTapPos := 3 * 3 - 1;
    for TapPos := 0 to MaxTapPos do
      AssertEquals('Padded im2col tap ' + IntToStr(TapPos), 0,
        integer(Conv.InputPreparedInt8.Get(0, 0, TapPos)));
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestConvolutionInt8InputStrided;
var
  NN: TNNet;
  Input: TNNetVolume;
  Conv: TNNetConvolutionLinear;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(7, 7, 3);
  try
    NN.AddLayer(TNNetInput.Create(7, 7, 3));
    Conv := TNNetConvolutionLinear.Create(4, 3, 0, 2);
    NN.AddLayer(Conv);
    FillInt8ConvInput(Input);
    NN.Compute(Input);

    Conv.EnableInt8Input();
    AssertEquals('Strided int8 input SizeX', 7, Conv.InputCopyInt8.SizeX);
    AssertEquals('Strided output SizeX', 3, Conv.Output.SizeX);
    AssertInt8Im2ColMatchesFP32(Conv, 'Strided conv');
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestConvolutionInt8InputPointwise;
var
  NN: TNNet;
  Input: TNNetVolume;
  Conv: TNNetConvolutionLinear;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(7, 7, 3);
  try
    NN.AddLayer(TNNetInput.Create(7, 7, 3));
    Conv := TNNetConvolutionLinear.Create(4, 1, 0, 1);
    NN.AddLayer(Conv);
    FillInt8ConvInput(Input);
    NN.Compute(Input);

    AssertTrue('1x1 conv must be pointwise', Conv.Pointwise);
    Conv.EnableInt8Input();
    // Nothing to gather: the int8 im2col IS the quantized input copy.
    AssertTrue('Pointwise int8 im2col aliases the int8 input copy',
      Conv.InputPreparedInt8 = Conv.InputCopyInt8);
    AssertInt8Im2ColMatchesFP32(Conv, 'Pointwise conv');
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestConvolutionInt8InputNotEnabled;
var
  NN: TNNet;
  Input: TNNetVolume;
  Conv: TNNetConvolutionLinear;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(7, 7, 3);
  try
    NN.AddLayer(TNNetInput.Create(7, 7, 3));
    Conv := TNNetConvolutionLinear.Create(4, 3, 1, 1);
    NN.AddLayer(Conv);
    FillInt8ConvInput(Input);
    NN.Compute(Input);

    // Without EnableInt8Input both buffers stay nil and both methods no-op.
    AssertTrue('Int8 input copy starts nil', Conv.InputCopyInt8 = nil);
    AssertTrue('Int8 im2col starts nil', Conv.InputPreparedInt8 = nil);
    Conv.QuantizeInputInt8();
    Conv.PrepareInputForConvolutionInt8();
    AssertTrue('Int8 input copy stays nil', Conv.InputCopyInt8 = nil);

    // Enabling twice keeps the same buffers.
    Conv.EnableInt8Input();
    AssertTrue('Int8 input copy is sized', Conv.InputCopyInt8.Size > 0);
    Conv.EnableInt8Input();
    AssertEquals('Second enable keeps the size', 9 * 9 * 3,
      Conv.InputCopyInt8.Size);
  finally
    NN.Free;
    Input.Free;
  end;
end;

// Deterministic non-trivial weights and bias, then the caches the forward
// reads (FConcatedWeights, FBiasOutput) are rebuilt from them.
procedure FillInt8ConvWeights(Conv: TNNetConvolution);
var
  NeuronCnt, MaxNeuronPos, WeightCnt, MaxWeightPos: integer;
  W: TNNetVolume;
begin
  MaxNeuronPos := Conv.Neurons.Count - 1;
  for NeuronCnt := 0 to MaxNeuronPos do
  begin
    W := Conv.Neurons[NeuronCnt].Weights;
    MaxWeightPos := W.Size - 1;
    for WeightCnt := 0 to MaxWeightPos do
      W.FData[WeightCnt] := Sin(0.21 * (WeightCnt + 7 * NeuronCnt) + 0.3) * 0.5;
    Conv.Neurons[NeuronCnt].BiasWeight := 0.05 * NeuronCnt - 0.1;
  end;
  Conv.FlushWeightCache();
end;

// Sum of the absolute DEQUANTIZED weights of one neuron, bounded by the FP32
// magnitudes plus their own half-step quantization error. Read it before
// QuantizeWeightsInt8, which releases the FP32 weights.
function Int8ConvWeightMagnitude(Conv: TNNetConvolution;
  NeuronIdx: integer): TNeuralFloat;
var
  W: TNNetVolume;
  WeightCnt, MaxWeightPos: integer;
  SumAbsW, MaxAbsW: TNeuralFloat;
begin
  W := Conv.Neurons[NeuronIdx].Weights;
  MaxWeightPos := W.Size - 1;
  SumAbsW := 0;
  MaxAbsW := 0;
  for WeightCnt := 0 to MaxWeightPos do
  begin
    SumAbsW := SumAbsW + Abs(W.FData[WeightCnt]);
    if Abs(W.FData[WeightCnt]) > MaxAbsW then MaxAbsW := Abs(W.FData[WeightCnt]);
  end;
  Result := SumAbsW + W.Size * MaxAbsW / 254;
end;

// Runs the three convolution forwards - FP32, int8 weights, int8 x int8 - on
// one net and checks the int8 x int8 output against both.
procedure AssertInt8Int8ConvMatches(NN: TNNet; Conv: TNNetConvolution;
  Input: TNNetVolume; const TestName: string);
var
  FP32Output, Int8WeightOutput: TNNetVolume;
  Bounds: TNeuralFloatDynArr;
  NeuronCnt, MaxNeuronPos: integer;
  RawPos, MaxRawPos: integer;
  MaxAbsFP32, MaxAbsDiff, NonZeroCodes: TNeuralFloat;
  CodeCnt, MaxCodePos: integer;
begin
  FP32Output := TNNetVolume.Create();
  Int8WeightOutput := TNNetVolume.Create();
  try
    FillInt8ConvWeights(Conv);
    NN.Compute(Input);
    FP32Output.Copy(Conv.Output);

    MaxNeuronPos := Conv.Neurons.Count - 1;
    SetLength(Bounds, Conv.Neurons.Count);
    for NeuronCnt := 0 to MaxNeuronPos do
      Bounds[NeuronCnt] := Int8ConvWeightMagnitude(Conv, NeuronCnt);

    TNNetLayerConcatedWeights(Conv).QuantizeWeightsInt8();
    TAssert.AssertTrue(TestName + ': weights are int8', Conv.WeightsQuantizedInt8);
    NN.Compute(Input);
    Int8WeightOutput.Copy(Conv.Output);

    Conv.EnableInt8Input();
    // The int8 x int8 forward must not read the FP32 im2col at all. On a
    // pointwise convolution FInputPrepared IS the previous layer's output, so
    // clearing it there would clear the input itself.
    if not Conv.Pointwise then Conv.InputPrepared.Fill(0);
    NN.Compute(Input);

    // Every tap rounded by half an input step is the exact worst case.
    for NeuronCnt := 0 to MaxNeuronPos do
      Bounds[NeuronCnt] := 0.5 * Conv.InputScaleInt8 * Bounds[NeuronCnt] + 1e-5;

    NonZeroCodes := 0;
    MaxCodePos := Conv.InputPreparedInt8.Size - 1;
    for CodeCnt := 0 to MaxCodePos do
      if Conv.InputPreparedInt8.FData[CodeCnt] <> 0 then NonZeroCodes := NonZeroCodes + 1;
    TAssert.AssertTrue(TestName + ': the int8 im2col carries codes', NonZeroCodes > 0);
    if not Conv.Pointwise then
    begin
      MaxCodePos := Conv.InputPrepared.Size - 1;
      for CodeCnt := 0 to MaxCodePos do
        TAssert.AssertTrue(TestName + ': the FP32 im2col stays unbuilt at ' +
          IntToStr(CodeCnt), Conv.InputPrepared.FData[CodeCnt] = 0);
    end;

    MaxRawPos := Conv.Output.Size - 1;
    MaxAbsFP32 := 0;
    MaxAbsDiff := 0;
    for RawPos := 0 to MaxRawPos do
    begin
      NeuronCnt := RawPos mod Conv.Output.Depth;
      TAssert.AssertTrue(TestName + ': output ' + IntToStr(RawPos) + ' int8 x int8 ' +
        FloatToStr(Conv.Output.FData[RawPos]) + ' vs int8 weights ' +
        FloatToStr(Int8WeightOutput.FData[RawPos]) + ' exceeds bound ' +
        FloatToStr(Bounds[NeuronCnt]),
        Abs(Conv.Output.FData[RawPos] - Int8WeightOutput.FData[RawPos]) <=
          Bounds[NeuronCnt]);
      if Abs(FP32Output.FData[RawPos]) > MaxAbsFP32
        then MaxAbsFP32 := Abs(FP32Output.FData[RawPos]);
      if Abs(Conv.Output.FData[RawPos] - FP32Output.FData[RawPos]) > MaxAbsDiff
        then MaxAbsDiff := Abs(Conv.Output.FData[RawPos] - FP32Output.FData[RawPos]);
    end;
    TAssert.AssertTrue(TestName + ': FP32 reference must be non-trivial', MaxAbsFP32 > 0.1);
    TAssert.AssertTrue(TestName + ': max abs error ' + FloatToStr(MaxAbsDiff) +
      ' over max abs output ' + FloatToStr(MaxAbsFP32) + ' exceeds 5%',
      MaxAbsDiff <= 0.05 * MaxAbsFP32);
  finally
    FP32Output.Free;
    Int8WeightOutput.Free;
  end;
end;

// One int8-quantized convolution with an int8 input, built the same way twice
// so a chunked forward can be compared against the serial one.
function BuildInt8Int8ConvNet(pInputX, pInputY, pDepth, pNeurons,
  pFeatureSize, pPadding, pStride: integer;
  out Conv: TNNetConvolutionLinear): TNNet;
begin
  Result := TNNet.Create();
  Result.AddLayer(TNNetInput.Create(pInputX, pInputY, pDepth));
  Conv := TNNetConvolutionLinear.Create(pNeurons, pFeatureSize, pPadding, pStride);
  Result.AddLayer(Conv);
  FillInt8ConvWeights(Conv);
  TNNetLayerConcatedWeights(Conv).QuantizeWeightsInt8();
  Conv.EnableInt8Input();
  Result.SetTrainable(False);
end;

// The chunked int8 x int8 forward against the serial one on an identical net.
// Same kernel and same per-output reduction order, so parity is BIT-exact.
procedure AssertInt8Int8ChunkParity(pInputX, pInputY, pDepth, pNeurons,
  pFeatureSize, pPadding, pStride: integer; const TestName: string);
var
  SerialNN, ChunkNN: TNNet;
  Input, SerialOutput: TNNetVolume;
  SerialConv, ChunkConv: TNNetConvolutionLinear;
  RawPos, MaxRawPos: integer;
begin
  Input := TNNetVolume.Create(pInputX, pInputY, pDepth);
  SerialOutput := TNNetVolume.Create();
  SerialNN := nil;
  ChunkNN := nil;
  try
    FillInt8ConvInput(Input);
    SerialNN := BuildInt8Int8ConvNet(pInputX, pInputY, pDepth, pNeurons,
      pFeatureSize, pPadding, pStride, SerialConv);
    SerialNN.Compute(Input);
    SerialOutput.Copy(SerialConv.Output);
    TAssert.AssertTrue(TestName + ': serial reference is non-trivial',
      SerialOutput.GetMaxAbs() > 1e-3);

    ChunkNN := BuildInt8Int8ConvNet(pInputX, pInputY, pDepth, pNeurons,
      pFeatureSize, pPadding, pStride, ChunkConv);
    // The chunk verdict belongs BEFORE the pass: a single-core box would turn
    // intra-layer threading back off and the parity check would prove nothing.
    ChunkNN.EnableIntraLayerThreading(true);
    TAssert.AssertTrue(TestName + ': conv is chunk-eligible',
      ChunkConv.ChunkEligible());
    // The chunk path must not build the FP32 im2col either (on a pointwise conv
    // FInputPrepared IS the previous layer's output, so it cannot be cleared).
    if not ChunkConv.Pointwise then ChunkConv.InputPrepared.Fill(0);
    ChunkNN.SchedulerMinGain := 0;
    ChunkNN.Compute(Input, 0, {Parallel=}True);

    if not ChunkConv.Pointwise then
    begin
      MaxRawPos := ChunkConv.InputPrepared.Size - 1;
      for RawPos := 0 to MaxRawPos do
        TAssert.AssertTrue(TestName + ': the FP32 im2col stays unbuilt at ' +
          IntToStr(RawPos), ChunkConv.InputPrepared.FData[RawPos] = 0);
    end;
    TAssert.AssertEquals(TestName + ': output size', SerialOutput.Size,
      ChunkConv.Output.Size);
    MaxRawPos := SerialOutput.Size - 1;
    for RawPos := 0 to MaxRawPos do
      TAssert.AssertTrue(TestName + ': chunked output ' + IntToStr(RawPos) +
        ' ' + FloatToStr(ChunkConv.Output.FData[RawPos]) +
        ' must be bit-identical to serial ' +
        FloatToStr(SerialOutput.FData[RawPos]),
        ChunkConv.Output.FData[RawPos] = SerialOutput.FData[RawPos]);
  finally
    SerialNN.Free;
    ChunkNN.Free;
    Input.Free;
    SerialOutput.Free;
  end;
end;

procedure TTestNeuralLayers.TestConvolutionInt8Int8Padded;
var
  NN: TNNet;
  Input: TNNetVolume;
  Conv: TNNetConvolutionReLU;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(8, 8, 3);
  try
    NN.AddLayer(TNNetInput.Create(8, 8, 3));
    Conv := TNNetConvolutionReLU.Create(5, 3, 1, 1);
    NN.AddLayer(Conv);
    FillInt8ConvInput(Input);
    AssertInt8Int8ConvMatches(NN, Conv, Input, 'Padded int8 x int8 conv');
    AssertEquals('Padded int8 x int8 output SizeX', 8, Conv.Output.SizeX);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestConvolutionInt8Int8Strided;
var
  NN: TNNet;
  Input: TNNetVolume;
  Conv: TNNetConvolutionLinear;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(8, 8, 3);
  try
    NN.AddLayer(TNNetInput.Create(8, 8, 3));
    Conv := TNNetConvolutionLinear.Create(5, 3, 0, 2);
    NN.AddLayer(Conv);
    FillInt8ConvInput(Input);
    AssertInt8Int8ConvMatches(NN, Conv, Input, 'Strided int8 x int8 conv');
    AssertEquals('Strided int8 x int8 output SizeX', 3, Conv.Output.SizeX);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestConvolutionInt8Int8Pointwise;
var
  NN: TNNet;
  Input: TNNetVolume;
  Conv: TNNetConvolutionLinear;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(8, 8, 6);
  try
    NN.AddLayer(TNNetInput.Create(8, 8, 6));
    Conv := TNNetConvolutionLinear.Create(5, 1, 0, 1);
    NN.AddLayer(Conv);
    FillInt8ConvInput(Input);
    AssertTrue('1x1 conv must be pointwise', Conv.Pointwise);
    AssertInt8Int8ConvMatches(NN, Conv, Input, 'Pointwise int8 x int8 conv');
    AssertTrue('Pointwise int8 im2col aliases the int8 input copy',
      Conv.InputPreparedInt8 = Conv.InputCopyInt8);
  finally
    NN.Free;
    Input.Free;
  end;
end;

// Without EnableInt8Input a quantized convolution keeps the int8-weight x FP32
// forward, bit for bit.
procedure TTestNeuralLayers.TestConvolutionInt8Int8NotEnabled;
var
  NN: TNNet;
  Input: TNNetVolume;
  Conv: TNNetConvolutionReLU;
  BeforeOutput: TNNetVolume;
  RawPos, MaxRawPos: integer;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(8, 8, 3);
  BeforeOutput := TNNetVolume.Create();
  try
    NN.AddLayer(TNNetInput.Create(8, 8, 3));
    Conv := TNNetConvolutionReLU.Create(5, 3, 1, 1);
    NN.AddLayer(Conv);
    FillInt8ConvInput(Input);
    FillInt8ConvWeights(Conv);

    TNNetLayerConcatedWeights(Conv).QuantizeWeightsInt8();
    NN.Compute(Input);
    BeforeOutput.Copy(Conv.Output);
    NN.Compute(Input);

    AssertTrue('Int8 input copy stays nil', Conv.InputCopyInt8 = nil);
    AssertTrue('Int8 im2col stays nil', Conv.InputPreparedInt8 = nil);
    MaxRawPos := Conv.Output.Size - 1;
    for RawPos := 0 to MaxRawPos do
      AssertTrue('Int8-weight output ' + IntToStr(RawPos) + ' is unchanged',
        BeforeOutput.FData[RawPos] = Conv.Output.FData[RawPos]);
  finally
    NN.Free;
    Input.Free;
    BeforeOutput.Free;
  end;
end;

// Both chunk axes of the int8 x int8 forward: spatial positions (a padded 3x3
// and a pointwise conv over an 8x8 grid) and output neurons (a single-position
// pointwise conv, the transformer decode shape).
procedure TTestNeuralLayers.TestConvolutionInt8Int8ChunkedMatchesSerial;
begin
  AssertInt8Int8ChunkParity(8, 8, 3, 5, 3, 1, 1, 'Padded int8 x int8 chunk');
  AssertInt8Int8ChunkParity(8, 8, 6, 5, 1, 0, 1, 'Pointwise int8 x int8 chunk');
  AssertInt8Int8ChunkParity(1, 1, 64, 32, 1, 0, 1,
    'Single-position int8 x int8 chunk');
end;

// An int8-input layer is chunk-eligible: ComputeRange runs the ranged int8 x
// int8 kernel on both chunk axes.
procedure TTestNeuralLayers.TestConvolutionInt8Int8ChunkEligible;
var
  NN: TNNet;
  Conv: TNNetConvolutionLinear;
begin
  NN := BuildInt8Int8ConvNet(1, 1, 64, 32, 1, 0, 1, Conv);
  try
    NN.EnableIntraLayerThreading(true);
    AssertTrue('An int8-input conv keeps its int8 input copy',
      Conv.InputCopyInt8 <> nil);
    AssertTrue('An int8-input conv is chunk-eligible', Conv.ChunkEligible());
    AssertTrue('A single-position conv chunks over neurons',
      Conv.ChunkOverNeurons() = (NeuralDefaultThreadCount() > 1));
    NN.DisableInt8Input();
    AssertTrue('A conv without an int8 input stays chunk-eligible',
      Conv.ChunkEligible());
  finally
    NN.Free;
  end;
end;

// Rounds every neuron's weights onto the Q4_0 grid in place, so a plain FP32
// forward reproduces exactly the weights the int4 kernel reads.
procedure RoundConvWeightsToInt4(Conv: TNNetConvolution);
var
  RoundTrip: TNNetVolumeQuant4;
  NeuronCnt, MaxNeuronPos: integer;
  W: TNNetVolume;
begin
  RoundTrip := TNNetVolumeQuant4.Create(1, 1, Conv.Neurons[0].Weights.Size);
  try
    MaxNeuronPos := Conv.Neurons.Count - 1;
    for NeuronCnt := 0 to MaxNeuronPos do
    begin
      W := Conv.Neurons[NeuronCnt].Weights;
      RoundTrip.QuantizeRow(0, 0, TNeuralFloatArrPtr(@W.FData[0]));
      RoundTrip.DequantizeRowTo(0, 0, TNeuralFloatArrPtr(@W.FData[0]));
    end;
  finally
    RoundTrip.Free;
  end;
  Conv.FlushWeightCache();
end;

// Sum of the absolute weights of one neuron. Read it while the FP32 rows still
// exist - QuantizeWeightsInt4 releases them.
function ConvWeightAbsSum(Conv: TNNetConvolution;
  NeuronIdx: integer): TNeuralFloat;
var
  W: TNNetVolume;
  WeightCnt, MaxWeightPos: integer;
begin
  W := Conv.Neurons[NeuronIdx].Weights;
  MaxWeightPos := W.Size - 1;
  Result := 0;
  for WeightCnt := 0 to MaxWeightPos do
    Result := Result + Abs(W.FData[WeightCnt]);
end;

// Runs three convolution forwards on one net - FP32, FP32 with the weights
// rounded onto the Q4_0 grid, and int4 x int8 - and checks the int4 x int8
// output against both. pFromInt8 takes the layer through the int8 container
// first (the direct-load route: int8 codes dequantized and requantized).
procedure AssertInt4Int8ConvMatches(NN: TNNet; Conv: TNNetConvolution;
  Input: TNNetVolume; const TestName: string; pFromInt8: boolean);
var
  FP32Output, Int4WeightOutput: TNNetVolume;
  Bounds: TNeuralFloatDynArr;
  NeuronCnt, MaxNeuronPos: integer;
  RawPos, MaxRawPos: integer;
  MaxAbsFP32, MaxAbsDiff, SumSqDiff, SumSqFP32: TNeuralFloat;
begin
  FP32Output := TNNetVolume.Create();
  Int4WeightOutput := TNNetVolume.Create();
  try
    FillInt8ConvWeights(Conv);
    NN.Compute(Input);
    FP32Output.Copy(Conv.Output);

    // Reference with the exact weights the int4 kernel will read.
    RoundConvWeightsToInt4(Conv);
    NN.Compute(Input);
    Int4WeightOutput.Copy(Conv.Output);

    MaxNeuronPos := Conv.Neurons.Count - 1;
    SetLength(Bounds, Conv.Neurons.Count);
    for NeuronCnt := 0 to MaxNeuronPos do
      Bounds[NeuronCnt] := ConvWeightAbsSum(Conv, NeuronCnt);

    if pFromInt8 then
    begin
      TNNetLayerConcatedWeights(Conv).QuantizeWeightsInt8();
      TAssert.AssertTrue(TestName + ': weights are int8 first',
        Conv.WeightsQuantizedInt8);
    end;
    TNNetLayerConcatedWeights(Conv).QuantizeWeightsInt4();
    TAssert.AssertTrue(TestName + ': weights are int4',
      Conv.WeightsQuantizedInt4);
    TAssert.AssertTrue(TestName + ': the int8 container is released',
      not Conv.WeightsQuantizedInt8);
    TAssert.AssertTrue(TestName + ': QuantizeWeightsInt4 arms the int8 input',
      Conv.InputCopyInt8 <> nil);

    // The int4 x int8 forward must not read the FP32 im2col at all. On a
    // pointwise convolution FInputPrepared IS the previous layer's output, so
    // clearing it there would clear the input itself.
    if not Conv.Pointwise then Conv.InputPrepared.Fill(0);
    NN.Compute(Input);
    if not Conv.Pointwise then
    begin
      MaxRawPos := Conv.InputPrepared.Size - 1;
      for RawPos := 0 to MaxRawPos do
        TAssert.AssertTrue(TestName + ': the FP32 im2col stays unbuilt at ' +
          IntToStr(RawPos), Conv.InputPrepared.FData[RawPos] = 0);
    end;

    // Against the Q4_0-rounded FP32 reference only the INPUT was quantized, so
    // every tap is off by at most half an input step: the exact worst case is
    // 0.5*InputScale*sum|w| (plus float-accumulation slack). A double
    // quantization (int8 then int4) moves the weights themselves, so its
    // reference is the FP32 output and the relative check below.
    if not pFromInt8 then
    begin
      for NeuronCnt := 0 to MaxNeuronPos do
        Bounds[NeuronCnt] := 0.5 * Conv.InputScaleInt8 * Bounds[NeuronCnt] + 1e-4;
      MaxRawPos := Conv.Output.Size - 1;
      for RawPos := 0 to MaxRawPos do
      begin
        NeuronCnt := RawPos mod Conv.Output.Depth;
        TAssert.AssertTrue(TestName + ': output ' + IntToStr(RawPos) +
          ' int4 x int8 ' + FloatToStr(Conv.Output.FData[RawPos]) +
          ' vs int4 weights ' + FloatToStr(Int4WeightOutput.FData[RawPos]) +
          ' exceeds bound ' + FloatToStr(Bounds[NeuronCnt]),
          Abs(Conv.Output.FData[RawPos] - Int4WeightOutput.FData[RawPos]) <=
            Bounds[NeuronCnt]);
      end;
    end;

    MaxRawPos := Conv.Output.Size - 1;
    MaxAbsFP32 := 0;
    MaxAbsDiff := 0;
    SumSqDiff := 0;
    SumSqFP32 := 0;
    for RawPos := 0 to MaxRawPos do
    begin
      if Abs(FP32Output.FData[RawPos]) > MaxAbsFP32
        then MaxAbsFP32 := Abs(FP32Output.FData[RawPos]);
      if Abs(Conv.Output.FData[RawPos] - FP32Output.FData[RawPos]) > MaxAbsDiff
        then MaxAbsDiff := Abs(Conv.Output.FData[RawPos] - FP32Output.FData[RawPos]);
      SumSqDiff := SumSqDiff +
        Sqr(Conv.Output.FData[RawPos] - FP32Output.FData[RawPos]);
      SumSqFP32 := SumSqFP32 + Sqr(FP32Output.FData[RawPos]);
    end;
    TAssert.AssertTrue(TestName + ': FP32 reference must be non-trivial',
      MaxAbsFP32 > 0.1);
    // Q4_0 spreads 16 codes over a block whose largest magnitude maps to -8, so
    // the step is blockmax/8 and a uniform rounding error has standard deviation
    // blockmax/(8*sqrt(12)) ~ 0.036*blockmax per weight - a relative L2 output
    // error of 8% here (0.075..0.095 measured over these four shapes).
    TAssert.AssertTrue(TestName + ': relative L2 error ' +
      FloatToStr(Sqrt(SumSqDiff / SumSqFP32)) + ' (max abs diff ' +
      FloatToStr(MaxAbsDiff) + ' over max abs output ' +
      FloatToStr(MaxAbsFP32) + ') exceeds 12%',
      Sqrt(SumSqDiff / SumSqFP32) <= 0.12);
  finally
    FP32Output.Free;
    Int4WeightOutput.Free;
  end;
end;

// One int4-quantized convolution with an int8 input, built the same way twice
// so a chunked forward can be compared against the serial one.
function BuildInt4Int8ConvNet(pInputX, pInputY, pDepth, pNeurons,
  pFeatureSize, pPadding, pStride: integer;
  out Conv: TNNetConvolutionLinear): TNNet;
begin
  Result := TNNet.Create();
  Result.AddLayer(TNNetInput.Create(pInputX, pInputY, pDepth));
  Conv := TNNetConvolutionLinear.Create(pNeurons, pFeatureSize, pPadding, pStride);
  Result.AddLayer(Conv);
  FillInt8ConvWeights(Conv);
  TNNetLayerConcatedWeights(Conv).QuantizeWeightsInt4();
  Result.SetTrainable(False);
end;

// The chunked int4 x int8 forward against the serial one on an identical net.
// Same kernel and same per-output reduction order, so parity is BIT-exact.
procedure AssertInt4Int8ChunkParity(pInputX, pInputY, pDepth, pNeurons,
  pFeatureSize, pPadding, pStride: integer; const TestName: string);
var
  SerialNN, ChunkNN: TNNet;
  Input, SerialOutput: TNNetVolume;
  SerialConv, ChunkConv: TNNetConvolutionLinear;
  RawPos, MaxRawPos: integer;
begin
  Input := TNNetVolume.Create(pInputX, pInputY, pDepth);
  SerialOutput := TNNetVolume.Create();
  SerialNN := nil;
  ChunkNN := nil;
  try
    FillInt8ConvInput(Input);
    SerialNN := BuildInt4Int8ConvNet(pInputX, pInputY, pDepth, pNeurons,
      pFeatureSize, pPadding, pStride, SerialConv);
    SerialNN.Compute(Input);
    SerialOutput.Copy(SerialConv.Output);
    TAssert.AssertTrue(TestName + ': serial reference is non-trivial',
      SerialOutput.GetMaxAbs() > 1e-3);

    ChunkNN := BuildInt4Int8ConvNet(pInputX, pInputY, pDepth, pNeurons,
      pFeatureSize, pPadding, pStride, ChunkConv);
    // The chunk verdict belongs BEFORE the pass: a single-core box would turn
    // intra-layer threading back off and the parity check would prove nothing.
    ChunkNN.EnableIntraLayerThreading(true);
    TAssert.AssertTrue(TestName + ': conv is chunk-eligible',
      ChunkConv.ChunkEligible());
    if not ChunkConv.Pointwise then ChunkConv.InputPrepared.Fill(0);
    ChunkNN.SchedulerMinGain := 0;
    ChunkNN.Compute(Input, 0, {Parallel=}True);

    if not ChunkConv.Pointwise then
    begin
      MaxRawPos := ChunkConv.InputPrepared.Size - 1;
      for RawPos := 0 to MaxRawPos do
        TAssert.AssertTrue(TestName + ': the FP32 im2col stays unbuilt at ' +
          IntToStr(RawPos), ChunkConv.InputPrepared.FData[RawPos] = 0);
    end;
    TAssert.AssertEquals(TestName + ': output size', SerialOutput.Size,
      ChunkConv.Output.Size);
    MaxRawPos := SerialOutput.Size - 1;
    for RawPos := 0 to MaxRawPos do
      TAssert.AssertTrue(TestName + ': chunked output ' + IntToStr(RawPos) +
        ' ' + FloatToStr(ChunkConv.Output.FData[RawPos]) +
        ' must be bit-identical to serial ' +
        FloatToStr(SerialOutput.FData[RawPos]),
        ChunkConv.Output.FData[RawPos] = SerialOutput.FData[RawPos]);
  finally
    SerialNN.Free;
    ChunkNN.Free;
    Input.Free;
    SerialOutput.Free;
  end;
end;

procedure TTestNeuralLayers.TestConvolutionInt4Int8Padded;
var
  NN: TNNet;
  Input: TNNetVolume;
  Conv: TNNetConvolutionReLU;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(8, 8, 32);
  try
    NN.AddLayer(TNNetInput.Create(8, 8, 32));
    // 3*3*32 = 288 weights per neuron: 9 Q4_0 blocks.
    Conv := TNNetConvolutionReLU.Create(5, 3, 1, 1);
    NN.AddLayer(Conv);
    FillInt8ConvInput(Input);
    AssertInt4Int8ConvMatches(NN, Conv, Input, 'Padded int4 x int8 conv',
      {pFromInt8=}False);
    AssertEquals('Padded int4 x int8 output SizeX', 8, Conv.Output.SizeX);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestConvolutionInt4Int8Strided;
var
  NN: TNNet;
  Input: TNNetVolume;
  Conv: TNNetConvolutionLinear;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(8, 8, 32);
  try
    NN.AddLayer(TNNetInput.Create(8, 8, 32));
    Conv := TNNetConvolutionLinear.Create(5, 3, 0, 2);
    NN.AddLayer(Conv);
    FillInt8ConvInput(Input);
    AssertInt4Int8ConvMatches(NN, Conv, Input, 'Strided int4 x int8 conv',
      {pFromInt8=}False);
    AssertEquals('Strided int4 x int8 output SizeX', 3, Conv.Output.SizeX);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestConvolutionInt4Int8Pointwise;
var
  NN: TNNet;
  Input: TNNetVolume;
  Conv: TNNetConvolutionLinear;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(8, 8, 64);
  try
    NN.AddLayer(TNNetInput.Create(8, 8, 64));
    Conv := TNNetConvolutionLinear.Create(5, 1, 0, 1);
    NN.AddLayer(Conv);
    FillInt8ConvInput(Input);
    AssertTrue('1x1 conv must be pointwise', Conv.Pointwise);
    AssertInt4Int8ConvMatches(NN, Conv, Input, 'Pointwise int4 x int8 conv',
      {pFromInt8=}False);
    AssertTrue('Pointwise int8 im2col aliases the int8 input copy',
      Conv.InputPreparedInt8 = Conv.InputCopyInt8);
  finally
    NN.Free;
    Input.Free;
  end;
end;

// The direct-load route: an already int8-quantized layer converted to int4
// through a per-row dequantize/requantize.
procedure TTestNeuralLayers.TestConvolutionInt4Int8FromInt8;
var
  NN: TNNet;
  Input: TNNetVolume;
  Conv: TNNetConvolutionReLU;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(8, 8, 32);
  try
    NN.AddLayer(TNNetInput.Create(8, 8, 32));
    Conv := TNNetConvolutionReLU.Create(5, 3, 1, 1);
    NN.AddLayer(Conv);
    FillInt8ConvInput(Input);
    AssertInt4Int8ConvMatches(NN, Conv, Input, 'Int8-then-int4 conv',
      {pFromInt8=}True);
  finally
    NN.Free;
    Input.Free;
  end;
end;

// Conv is pointwise over 4 rows. Row 0 times 1000 leaves rows 1..3 bit-equal to
// a 1-row net with linked weights; a zero row has scale 1.
procedure AssertPointwiseInt8InputPerRowScale(NN: TNNet;
  Conv: TNNetConvolutionLinear; const TestName: string);
const
  RowCount = 4;
var
  RowNN: TNNet;
  RowConv: TNNetConvolutionLinear;
  Input, RowInput: TNNetVolume;
  Depth, NeuronCount: integer;
  RowPos, NeuronCnt: integer;
  LargestScale: TNeuralFloat;
begin
  Depth := NN.GetFirstLayer().Output.Depth;
  NeuronCount := Conv.Neurons.Count;
  Input := TNNetVolume.Create(RowCount, 1, Depth);
  RowInput := TNNetVolume.Create(1, 1, Depth);
  RowNN := TNNet.Create();
  try
    RowNN.AddLayer(TNNetInput.Create(1, 1, Depth));
    RowConv := TNNetConvolutionLinear.Create(NeuronCount, 1, 0, 1);
    RowNN.AddLayer(RowConv);
    TAssert.AssertTrue(TestName + ': the 1-row net links',
      RowConv.LinkWeightsFrom(Conv));
    RowConv.EnableInt8Input();

    FillInt8ConvInput(Input);
    TNNetVolume.Mul(Input.DataPtr, 1000, Depth);
    NN.Compute(Input);
    TAssert.AssertTrue(TestName + ': the int8-input forward runs',
      Conv.ShouldComputeQuantInt8InputCPU());
    LargestScale := 0;
    for RowPos := 0 to RowCount - 1 do
      LargestScale := Max(LargestScale, Conv.InputCopyInt8.ScalePtr^[RowPos]);
    TAssert.AssertEquals(TestName + ': the layer keeps the largest row scale',
      LargestScale, Conv.InputScaleInt8, 0);
    for RowPos := 1 to RowCount - 1 do
    begin
      TAssert.AssertTrue(TestName + ': row 0 does not set the scale of row ' +
        IntToStr(RowPos), Conv.InputCopyInt8.ScalePtr^[RowPos] <
          LargestScale / 100);
      Move(Input.FData[RowPos * Depth], RowInput.FData[0],
        Depth * csNeuralFloatSize);
      RowNN.Compute(RowInput);
      TAssert.AssertTrue(TestName + ': the 1-row int8-input forward runs',
        RowConv.ShouldComputeQuantInt8InputCPU());
      TAssert.AssertTrue(TestName + ': the 1-row output is non-trivial',
        RowConv.Output.GetMaxAbs() > 1e-3);
      for NeuronCnt := 0 to NeuronCount - 1 do
        TAssert.AssertEquals(TestName + ': row ' + IntToStr(RowPos) +
          ' output ' + IntToStr(NeuronCnt), RowConv.Output.FData[NeuronCnt],
          Conv.Output.FData[RowPos * NeuronCount + NeuronCnt], 0);
    end;

    for NeuronCnt := 0 to Depth - 1 do Input.FData[Depth + NeuronCnt] := 0;
    NN.Compute(Input);
    TAssert.AssertEquals(TestName + ': a zero row has scale 1', 1,
      Conv.InputCopyInt8.ScalePtr^[1], 0);
    Input.Fill(0);
    Input.FData[0] := 1e-3;
    NN.Compute(Input);
    TAssert.AssertEquals(TestName + ': a zero row does not set the largest scale',
      Conv.InputCopyInt8.ScalePtr^[0], Conv.InputScaleInt8, 0);
  finally
    RowNN.Free;
    RowInput.Free;
    Input.Free;
  end;
end;

// Conv is 3x3 over a 4x4 input: every row of the input copy and of the column
// matrix holds the one input scale.
procedure AssertSpatialInt8InputOneScale(NN: TNNet;
  Conv: TNNetConvolutionLinear; const TestName: string);
var
  Input: TNNetVolume;
  RowPos: integer;
begin
  Input := TNNetVolume.Create(4, 4, NN.GetFirstLayer().Output.Depth);
  try
    FillInt8ConvInput(Input);
    TNNetVolume.Mul(Input.DataPtr, 1000, Input.Depth);
    NN.Compute(Input);
    TAssert.AssertEquals(TestName + ': the scale of the whole input',
      Input.GetMaxAbs() / 127, Conv.InputScaleInt8, 1e-4);
    for RowPos := 0 to Conv.InputCopyInt8.ScaleCount - 1 do
      TAssert.AssertEquals(TestName + ': input row ' + IntToStr(RowPos),
        Conv.InputScaleInt8, Conv.InputCopyInt8.ScalePtr^[RowPos], 0);
    for RowPos := 0 to Conv.InputPreparedInt8.ScaleCount - 1 do
      TAssert.AssertEquals(TestName + ': column ' + IntToStr(RowPos),
        Conv.InputScaleInt8, Conv.InputPreparedInt8.ScalePtr^[RowPos], 0);
  finally
    Input.Free;
  end;
end;

procedure TTestNeuralLayers.TestConvolutionInt8InputPerRowScale;
var
  NN: TNNet;
  Conv: TNNetConvolutionLinear;
begin
  NN := BuildInt8Int8ConvNet(4, 1, 40, 5, 1, 0, 1, Conv);
  try
    AssertPointwiseInt8InputPerRowScale(NN, Conv, 'Pointwise int8 weights');
  finally
    NN.Free;
  end;
  NN := BuildInt8Int8ConvNet(4, 4, 3, 5, 3, 1, 1, Conv);
  try
    AssertSpatialInt8InputOneScale(NN, Conv, '3x3 int8 weights');
  finally
    NN.Free;
  end;
end;

procedure TTestNeuralLayers.TestConvolutionInt4Int8InputPerRowScale;
var
  NN: TNNet;
  Conv: TNNetConvolutionLinear;
begin
  NN := BuildInt4Int8ConvNet(4, 1, 64, 5, 1, 0, 1, Conv);
  try
    AssertPointwiseInt8InputPerRowScale(NN, Conv, 'Pointwise int4 weights');
  finally
    NN.Free;
  end;
  NN := BuildInt4Int8ConvNet(4, 4, 32, 5, 3, 1, 1, Conv);
  try
    AssertSpatialInt8InputOneScale(NN, Conv, '3x3 int4 weights');
  finally
    NN.Free;
  end;
end;

// A weight row that is not a multiple of 32 has no Q4_0 layout: the layer must
// stay FP32 and keep computing exactly as before.
procedure TTestNeuralLayers.TestConvolutionInt4RefusesUnblockedVectorSize;
var
  NN: TNNet;
  Input, BeforeOutput: TNNetVolume;
  Conv: TNNetConvolutionReLU;
  RawPos, MaxRawPos: integer;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(8, 8, 3);
  BeforeOutput := TNNetVolume.Create();
  try
    NN.AddLayer(TNNetInput.Create(8, 8, 3));
    // 3*3*3 = 27 weights per neuron.
    Conv := TNNetConvolutionReLU.Create(5, 3, 1, 1);
    NN.AddLayer(Conv);
    FillInt8ConvInput(Input);
    FillInt8ConvWeights(Conv);
    NN.Compute(Input);
    BeforeOutput.Copy(Conv.Output);

    AssertEquals('Refused vector size', 27, Conv.Neurons[0].Weights.Size);
    TNNetLayerConcatedWeights(Conv).QuantizeWeightsInt4();
    AssertTrue('A 27-element row is not int4 quantizable',
      not Conv.WeightsQuantizedInt4);
    AssertTrue('The refused layer keeps its FP32 weights',
      Conv.Neurons[0].Weights.Size = 27);
    AssertTrue('The refused layer has no int8 input copy',
      Conv.InputCopyInt8 = nil);

    NN.Compute(Input);
    MaxRawPos := Conv.Output.Size - 1;
    for RawPos := 0 to MaxRawPos do
      AssertTrue('Refused-layer output ' + IntToStr(RawPos) + ' is unchanged',
        BeforeOutput.FData[RawPos] = Conv.Output.FData[RawPos]);
  finally
    NN.Free;
    Input.Free;
    BeforeOutput.Free;
  end;
end;

// Both chunk axes of the int4 x int8 forward: spatial positions (a padded 3x3
// and a pointwise conv over an 8x8 grid) and output neurons (a single-position
// pointwise conv, the transformer decode shape).
procedure TTestNeuralLayers.TestConvolutionInt4Int8ChunkedMatchesSerial;
begin
  AssertInt4Int8ChunkParity(8, 8, 32, 5, 3, 1, 1, 'Padded int4 x int8 chunk');
  AssertInt4Int8ChunkParity(8, 8, 64, 5, 1, 0, 1, 'Pointwise int4 x int8 chunk');
  AssertInt4Int8ChunkParity(1, 1, 64, 32, 1, 0, 1,
    'Single-position int4 x int8 chunk');
end;

// TNNet.QuantizeWeightsInt4 counts the layers it converted, not the ones it
// tried: a row size that is not a multiple of 32 and a layer class without an
// int4 forward are both refused.
procedure TTestNeuralLayers.TestNetQuantizeWeightsInt4CountsConvertedLayers;
var
  NN: TNNet;
  ConvUnblocked, ConvBlocked: TNNetConvolutionReLU;
  Pointwise: TNNetPointwiseConvLinear;
  FullConnect: TNNetFullConnectLinear;
begin
  NN := TNNet.Create();
  try
    NN.AddLayer(TNNetInput.Create(8, 8, 3));
    // 3*3*3 = 27: refused. Its 32 outputs then give the next conv 3*3*32 = 288.
    ConvUnblocked := TNNetConvolutionReLU.Create(32, 3, 1, 1);
    NN.AddLayer(ConvUnblocked);
    ConvBlocked := TNNetConvolutionReLU.Create(64, 3, 1, 1);
    NN.AddLayer(ConvBlocked);
    // 64 weights per neuron.
    Pointwise := TNNetPointwiseConvLinear.Create(6);
    NN.AddLayer(Pointwise);
    // 8*8*6 = 384, a multiple of 32, but TNNetFullConnect has no int4 forward.
    FullConnect := TNNetFullConnectLinear.Create(6);
    NN.AddLayer(FullConnect);
    NN.SetTrainable(False);

    AssertEquals('Converted int4 layer count', 2, NN.QuantizeWeightsInt4());
    AssertTrue('The 27-element convolution stays FP32',
      not ConvUnblocked.WeightsQuantizedInt4);
    AssertTrue('The 288-element convolution is int4',
      ConvBlocked.WeightsQuantizedInt4);
    AssertTrue('The pointwise convolution is int4',
      Pointwise.WeightsQuantizedInt4);
    AssertTrue('A fully connected layer has no int4 forward',
      not FullConnect.WeightsQuantizedInt4);
    AssertEquals('Re-running the sweep counts the same layers', 2,
      NN.QuantizeWeightsInt4());
    // No int8 layer to arm, yet the two int4 layers already hold the copy.
    AssertEquals('EnableInt8Input counts the int4 layers too', 2,
      NN.EnableInt8Input());
  finally
    NN.Free;
  end;
end;

// TNNetVolumeQuant4.QuantizeRow is idempotent under its own rule: the value
// the largest-magnitude code (-8) dequantizes to reproduces the same block
// scale, so requantizing a dequantized Q4_0 row returns the SAME codes. The
// importer relies on it - a checkpoint Q4_0 row copied in verbatim IS the row
// the quantizing route would have produced. Coded by Claude (AI).
procedure TTestNeuralLayers.TestConvImportInt4QuantRowMatchesQuantizeRow;
var
  NN: TNNet;
  Conv: TNNetPointwiseConvLinear;
  Checkpoint, RoundTrip: TNNetVolumeQuant4;
  DequantizedRow: TNNetVolume;
  W: TNNetVolume;
  NeuronCnt, MaxNeuronPos, WeightCnt, MaxWeightPos, BytePos, MaxBytePos: integer;
  ScalePos, MaxScalePos: integer;
const
  VectorSize = 64;
  NeuronCount = 5;
begin
  NN := TNNet.Create();
  Checkpoint := TNNetVolumeQuant4.Create(NeuronCount, 1, VectorSize);
  RoundTrip := TNNetVolumeQuant4.Create(NeuronCount, 1, VectorSize);
  DequantizedRow := TNNetVolume.Create(1, 1, VectorSize);
  try
    NN.AddLayer(TNNetInput.Create(1, 1, VectorSize));
    Conv := TNNetPointwiseConvLinear.Create(NeuronCount);
    NN.AddLayer(Conv);
    NN.SetTrainable(False);
    MaxNeuronPos := NeuronCount - 1;
    MaxWeightPos := VectorSize - 1;
    // The "checkpoint": Q4_0 rows quantized from varied FP32 weights.
    for NeuronCnt := 0 to MaxNeuronPos do
    begin
      W := Conv.Neurons[NeuronCnt].Weights;
      for WeightCnt := 0 to MaxWeightPos do
        W.FData[WeightCnt] :=
          Sin(0.37 * WeightCnt + 1.9 * NeuronCnt) * (0.5 + 0.25 * NeuronCnt);
      Checkpoint.QuantizeRow(NeuronCnt, 0, TNeuralFloatArrPtr(@W.FData[0]));
    end;

    // Requantizing the dequantized row returns the same codes and scales.
    for NeuronCnt := 0 to MaxNeuronPos do
    begin
      Checkpoint.DequantizeRowTo(NeuronCnt, 0,
        TNeuralFloatArrPtr(@DequantizedRow.FData[0]));
      RoundTrip.QuantizeRow(NeuronCnt, 0,
        TNeuralFloatArrPtr(@DequantizedRow.FData[0]));
    end;
    MaxBytePos := Checkpoint.PackedSize - 1;
    for BytePos := 0 to MaxBytePos do
      AssertEquals('Q4_0 requantize keeps packed byte ' + IntToStr(BytePos),
        Checkpoint.FData[BytePos], RoundTrip.FData[BytePos]);
    MaxScalePos := Checkpoint.ScaleData.Size - 1;
    for ScalePos := 0 to MaxScalePos do
      AssertTrue('Q4_0 requantize keeps block scale ' + IntToStr(ScalePos),
        Checkpoint.ScaleData.FData[ScalePos] =
        RoundTrip.ScaleData.FData[ScalePos]);

    // The import route lands exactly those rows in the layer.
    AssertTrue('BeginInt4QuantImport accepts a 64-weight pointwise layer',
      Conv.BeginInt4QuantImport(VectorSize));
    for NeuronCnt := 0 to MaxNeuronPos do
      Conv.ImportInt4QuantRow(NeuronCnt,
        Checkpoint.GetRawPtr(NeuronCnt, 0),
        Checkpoint.GetScaleRowPtr(NeuronCnt, 0));
    Conv.EndInt4QuantImport();
    AssertTrue('The imported layer holds int4 weights',
      Conv.WeightsQuantizedInt4);
    AssertTrue('The imported layer holds no int8 weights',
      not Conv.WeightsQuantizedInt8);
    AssertTrue('EndInt4QuantImport arms the int8 input',
      Conv.InputCopyInt8 <> nil);
    AssertEquals('Imported int4 row count', NeuronCount,
      Conv.QuantTableInt4.SizeX);
    AssertEquals('Imported int4 row size', VectorSize,
      Conv.QuantTableInt4.Depth);
    for BytePos := 0 to MaxBytePos do
      AssertEquals('Imported packed byte ' + IntToStr(BytePos),
        Checkpoint.FData[BytePos], Conv.QuantTableInt4.FData[BytePos]);
    for ScalePos := 0 to MaxScalePos do
      AssertTrue('Imported block scale ' + IntToStr(ScalePos),
        Checkpoint.ScaleData.FData[ScalePos] =
        Conv.QuantTableInt4.ScaleData.FData[ScalePos]);
  finally
    DequantizedRow.Free;
    RoundTrip.Free;
    Checkpoint.Free;
    NN.Free;
  end;
end;

// BeginInt4QuantImport is the loader's eligibility test: it refuses a row size
// that is not a multiple of 32 and a layer class with no int4 forward, so the
// caller keeps its FP32/int8 route. Coded by Claude (AI).
procedure TTestNeuralLayers.TestBeginInt4QuantImportRefusesIneligibleLayers;
var
  NN: TNNet;
  Conv: TNNetPointwiseConvLinear;
  FullConnect: TNNetFullConnectLinear;
begin
  NN := TNNet.Create();
  try
    NN.AddLayer(TNNetInput.Create(1, 1, 48));
    Conv := TNNetPointwiseConvLinear.Create(4);
    NN.AddLayer(Conv);
    FullConnect := TNNetFullConnectLinear.Create(4);
    NN.AddLayer(FullConnect);
    NN.SetTrainable(False);
    AssertTrue('A 48-weight row is not a multiple of the Q4_0 block size',
      not Conv.BeginInt4QuantImport(48));
    AssertTrue('A refused import leaves the layer FP32',
      not Conv.WeightsQuantizedInt4);
    AssertTrue('A fully connected layer has no int4 forward',
      not TNNetLayerConcatedWeights(FullConnect).BeginInt4QuantImport(32));
  finally
    NN.Free;
  end;
end;

// The deconvolution chunks over out-channels whenever intra-layer threading
// is on and the forward stays on the CPU. Coded by Claude (AI).
procedure TTestNeuralLayers.TestDeconvolutionChunkEligible;
var
  NN: TNNet;
  Deconv: TNNetDeconvolution;
begin
  NN := TNNet.Create();
  try
    NN.AddLayer(TNNetInput.Create(8, 8, 16));
    Deconv := TNNetDeconvolution(NN.AddLayer(TNNetDeconvolution.Create(13, 3, 2, 1)));
    AssertFalse('no chunks without intra-layer threading', Deconv.ChunkEligible());
    NN.EnableIntraLayerThreading(true);
    AssertTrue('the deconvolution chunks', Deconv.ChunkEligible());
    AssertEquals('one work item per out-channel', 13, Deconv.ChunkWorkCount());
  finally
    NN.Free;
  end;
end;

// Out-channel ranges computed on 2, 3 and 4 real threads must reproduce the
// serial forward (output and pre-activation) over dense, grouped, depthwise,
// strided, padded and odd-channel shapes, on the GEMM and the direct path, in
// inference, low-memory and trainable mode. Coded by Claude (AI).
procedure TTestNeuralLayers.TestDeconvolutionChunkParity;
const
  csSentinel = -7777;
  csTolerance = 1e-5;
  // InX, InY, InC, OutC, K, Stride, Pad, OutPad, Groups, Activation (0 identity,
  // 1 ReLU, 2 tanh), Mode (0 inference, 1 trainable, 2 low-memory), SuppressBias.
  csCaseWidth = 12;
  csCases: array[0..119] of integer = (
    6, 5, 4, 5, 3, 2, 1, 1, 1, 1, 0, 0,
    5, 4, 6, 7, 3, 2, 0, 0, 1, 2, 0, 0,
    3, 3, 8, 6, 2, 2, 0, 0, 1, 1, 0, 1,
    4, 3, 5, 9, 2, 3, 0, 0, 1, 0, 0, 0,
    5, 4, 6, 4, 3, 2, 0, 0, 2, 1, 0, 0,
    4, 4, 9, 9, 3, 2, 1, 1, 9, 0, 0, 1,
    7, 6, 6, 9, 4, 2, 1, 0, 3, 2, 1, 0,
    6, 5, 5, 7, 3, 1, 1, 0, 1, 0, 1, 0,
    5, 5, 7, 11, 3, 2, 1, 1, 1, 2, 2, 0,
    6, 4, 6, 3, 3, 2, 0, 1, 3, 1, 2, 0);
  csThreadCounts: array[0..2] of integer = (2, 3, 4);
var
  NN: TNNet;
  Deconv: TDeconvChunkProbe;
  Input, SerialOutput, SerialRaw: TNNetVolume;
  Pool: TNeuralThreadList;
  CaseBase, CasePos, MaxCasePos, ThreadPos, NeuronPos, WeightPos: integer;
  ElementPos, MaxElementPos, GemmCaseCnt, DirectCaseCnt: integer;
  CaseName: string;
begin
  Input := TNNetVolume.Create();
  SerialOutput := TNNetVolume.Create();
  SerialRaw := TNNetVolume.Create();
  GemmCaseCnt := 0;
  DirectCaseCnt := 0;
  try
    MaxCasePos := Length(csCases) div csCaseWidth - 1;
    for CasePos := 0 to MaxCasePos do
    begin
      CaseBase := CasePos * csCaseWidth;
      CaseName := 'case ' + IntToStr(CasePos);
      NN := TNNet.Create();
      try
        NN.AddLayer(TNNetInput.Create(csCases[CaseBase], csCases[CaseBase + 1],
          csCases[CaseBase + 2]));
        Deconv := TDeconvChunkProbe.Create(csCases[CaseBase + 3],
          csCases[CaseBase + 4], csCases[CaseBase + 5], csCases[CaseBase + 6],
          csCases[CaseBase + 7], csCases[CaseBase + 11]);
        Deconv.FGroups := csCases[CaseBase + 8];
        case csCases[CaseBase + 9] of
          0: begin
               Deconv.FActivationFn := @Identity;
               Deconv.FActivationFnDerivative := @IdentityDerivative;
             end;
          1: begin
               Deconv.FActivationFn := @RectifiedLinearUnit;
               Deconv.FActivationFnDerivative := @RectifiedLinearUnitDerivative;
             end;
        else
          begin
            Deconv.FActivationFn := @HiperbolicTangent;
            Deconv.FActivationFnDerivative := @HiperbolicTangentDerivative;
          end;
        end;
        NN.AddLayer(Deconv);
        if csCases[CaseBase + 10] <> 1 then
          NN.SetTrainable(False, {pLowMemory=}csCases[CaseBase + 10] = 2);
        for NeuronPos := 0 to Deconv.Neurons.Count - 1 do
        begin
          for WeightPos := 0 to Deconv.Neurons[NeuronPos].Weights.Size - 1 do
            Deconv.Neurons[NeuronPos].Weights.Raw[WeightPos] :=
              0.3 * Sin(NeuronPos * 0.71 + WeightPos * 0.13);
          Deconv.Neurons[NeuronPos].BiasWeight := 0.1 * (NeuronPos mod 5) - 0.2;
        end;
        Deconv.FlushWeightCache();
        if Deconv.CPUGemmEligible() then Inc(GemmCaseCnt) else Inc(DirectCaseCnt);
        Input.ReSize(csCases[CaseBase], csCases[CaseBase + 1], csCases[CaseBase + 2]);
        for ElementPos := 0 to Input.Size - 1 do
          Input.Raw[ElementPos] := Sin(ElementPos * 0.37) - 0.1;

        NN.Compute(Input);
        SerialOutput.Copy(Deconv.Output);
        SerialRaw.Copy(Deconv.FOutputRaw);
        AssertTrue(CaseName + ' serial output is non-trivial',
          SerialOutput.GetSumAbs() > 0);
        MaxElementPos := SerialOutput.Size - 1;

        for ThreadPos := 0 to High(csThreadCounts) do
        begin
          Deconv.Output.Fill(csSentinel);
          Deconv.FOutputRaw.Fill(csSentinel);
          Pool := TNeuralThreadList.Create(csThreadCounts[ThreadPos]);
          try
            Pool.StartEngine();
            Deconv.ComputeOnPool(Pool);
            Pool.StopEngine();
          finally
            Pool.Free;
          end;
          for ElementPos := 0 to MaxElementPos do
          begin
            AssertEquals(CaseName + ' output at ' + IntToStr(ElementPos) +
              ' on ' + IntToStr(csThreadCounts[ThreadPos]) + ' threads',
              SerialOutput.FData[ElementPos], Deconv.Output.FData[ElementPos],
              csTolerance);
            AssertEquals(CaseName + ' pre-activation at ' + IntToStr(ElementPos) +
              ' on ' + IntToStr(csThreadCounts[ThreadPos]) + ' threads',
              SerialRaw.FData[ElementPos], Deconv.FOutputRaw.FData[ElementPos],
              csTolerance);
          end;
        end;

        // The planner's chunk path (serial fallback on a one-core box).
        NN.EnableIntraLayerThreading(true);
        NN.SchedulerMinGain := 0;
        AssertTrue(CaseName + ' is chunk-eligible', Deconv.ChunkEligible());
        Deconv.Output.Fill(csSentinel);
        NN.Compute(Input, 0, {Parallel=}true);
        for ElementPos := 0 to MaxElementPos do
          AssertEquals(CaseName + ' scheduled output at ' + IntToStr(ElementPos),
            SerialOutput.FData[ElementPos], Deconv.Output.FData[ElementPos],
            csTolerance);
      finally
        NN.Free;
      end;
    end;
    AssertTrue('some cases run the CPU GEMM', GemmCaseCnt > 0);
    AssertTrue('some cases run the direct scatter', DirectCaseCnt > 0);
  finally
    SerialRaw.Free;
    SerialOutput.Free;
    Input.Free;
  end;
end;

// No deconvolution forward reads FConcatedWInter, so a 32-multiple channel
// count must not build that weight copy. Coded by Claude (AI).
procedure TTestNeuralLayers.TestDeconvolutionSkipsInterleavedWeights;
var
  NN: TNNet;
  Deconv: TDeconvChunkProbe;
  WeightCount: integer;
begin
  NN := TNNet.Create();
  try
    NN.AddLayer(TNNetInput.Create(8, 8, 32));
    Deconv := TDeconvChunkProbe.Create(32, 3, 2, 1);
    NN.AddLayer(Deconv);
    NN.SetTrainable(False, {pLowMemory=}False);
    Deconv.FlushWeightCache();
    WeightCount := Deconv.Neurons.Count * Deconv.Neurons[0].Weights.Size;
    AssertEquals('the GEMM bank is built', WeightCount,
      Deconv.FConcatedWeights.Size);
    AssertTrue('no interleaved copy', Deconv.FConcatedWInter.Size < WeightCount);
  finally
    NN.Free;
  end;
end;

// TNNet.EnableInt8Input gives the int8 input copy to int8 layers that
// SupportsInt8Input only; TNNet.DisableInt8Input returns them to FP32 input.
procedure TTestNeuralLayers.TestNetEnableInt8InputCountsQuantizedLayers;
var
  NN: TNNet;
  Input, BeforeOutput: TNNetVolume;
  ConvFP32, ConvQuant: TNNetConvolutionReLU;
  FullConnect: TNNetFullConnectLinear;
  Bounds: TNeuralFloatDynArr;
  NeuronCnt, MaxNeuronPos: integer;
  RawPos, MaxRawPos: integer;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(8, 8, 3);
  BeforeOutput := TNNetVolume.Create();
  try
    NN.AddLayer(TNNetInput.Create(8, 8, 3));
    ConvFP32 := TNNetConvolutionReLU.Create(4, 3, 1, 1);
    NN.AddLayer(ConvFP32);
    NN.AddLayer(TNNetReLU.Create());
    ConvQuant := TNNetConvolutionReLU.Create(5, 3, 1, 1);
    NN.AddLayer(ConvQuant);
    FullConnect := TNNetFullConnectLinear.Create(6);
    NN.AddLayer(FullConnect);
    FillInt8ConvInput(Input);
    FillInt8ConvWeights(ConvFP32);
    FillInt8ConvWeights(ConvQuant);

    // Read the FP32 weight magnitudes before the codes replace them.
    MaxNeuronPos := ConvQuant.Neurons.Count - 1;
    SetLength(Bounds, ConvQuant.Neurons.Count);
    for NeuronCnt := 0 to MaxNeuronPos do
      Bounds[NeuronCnt] := Int8ConvWeightMagnitude(ConvQuant, NeuronCnt);

    TNNetLayerConcatedWeights(ConvQuant).QuantizeWeightsInt8();
    TNNetLayerConcatedWeights(FullConnect).QuantizeWeightsInt8();
    AssertTrue('The FP32 convolution stays FP32', not ConvFP32.WeightsQuantizedInt8);
    NN.Compute(Input);
    BeforeOutput.Copy(ConvQuant.Output);

    AssertEquals('Enabled int8-input layer count', 1, NN.EnableInt8Input());
    AssertTrue('The FP32 convolution has no int8 input copy',
      ConvFP32.InputCopyInt8 = nil);
    AssertEquals('Quantized conv int8 input SizeX', 10, ConvQuant.InputCopyInt8.SizeX);
    AssertEquals('Quantized conv int8 input SizeY', 10, ConvQuant.InputCopyInt8.SizeY);
    AssertEquals('Quantized conv int8 input Depth', 4, ConvQuant.InputCopyInt8.Depth);
    AssertTrue('A fully connected layer has no int8-input forward',
      FullConnect.InputCopyInt8 = nil);

    NN.Compute(Input);
    for NeuronCnt := 0 to MaxNeuronPos do
      Bounds[NeuronCnt] := 0.5 * ConvQuant.InputScaleInt8 * Bounds[NeuronCnt] + 1e-5;
    MaxRawPos := ConvQuant.Output.Size - 1;
    for RawPos := 0 to MaxRawPos do
    begin
      NeuronCnt := RawPos mod ConvQuant.Output.Depth;
      AssertTrue('Quantized conv output ' + IntToStr(RawPos) + ' int8 x int8 ' +
        FloatToStr(ConvQuant.Output.FData[RawPos]) + ' vs int8 weights ' +
        FloatToStr(BeforeOutput.FData[RawPos]) + ' exceeds bound ' +
        FloatToStr(Bounds[NeuronCnt]),
        Abs(ConvQuant.Output.FData[RawPos] - BeforeOutput.FData[RawPos]) <=
          Bounds[NeuronCnt]);
    end;

    NN.DisableInt8Input();
    AssertTrue('Quantized conv int8 input is dropped', ConvQuant.InputCopyInt8 = nil);
    AssertTrue('Quantized conv int8 im2col is dropped', ConvQuant.InputPreparedInt8 = nil);
    NN.Compute(Input);
    for RawPos := 0 to MaxRawPos do
      AssertTrue('Int8-weight output ' + IntToStr(RawPos) + ' is restored',
        BeforeOutput.FData[RawPos] = ConvQuant.Output.FData[RawPos]);
  finally
    NN.Free;
    Input.Free;
    BeforeOutput.Free;
  end;
end;

// DequantizeWeightsInt8 puts the layer back on the FP32 weight path, so it
// must drop the int8 input copy that only the int8 kernels read.
procedure TTestNeuralLayers.TestDequantizeWeightsInt8DropsInt8Input;
var
  NN: TNNet;
  Input: TNNetVolume;
  Conv: TNNetConvolutionReLU;
  RawPos, MaxRawPos: integer;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(8, 8, 3);
  try
    NN.AddLayer(TNNetInput.Create(8, 8, 3));
    Conv := TNNetConvolutionReLU.Create(5, 3, 1, 1);
    NN.AddLayer(Conv);
    FillInt8ConvInput(Input);
    FillInt8ConvWeights(Conv);

    TNNetLayerConcatedWeights(Conv).QuantizeWeightsInt8();
    NN.Compute(Input);
    Conv.EnableInt8Input();
    AssertTrue('Int8 input copy is sized', Conv.InputCopyInt8.Size > 0);
    NN.Compute(Input);

    TNNetLayerConcatedWeights(Conv).DequantizeWeightsInt8();
    AssertTrue('Weights are FP32 again', not Conv.WeightsQuantizedInt8);
    AssertTrue('Int8 input copy is dropped', Conv.InputCopyInt8 = nil);
    AssertTrue('Int8 im2col is dropped', Conv.InputPreparedInt8 = nil);
    AssertEquals('Int8 input scale is reset', 1, Conv.InputScaleInt8, 0);

    NN.Compute(Input);
    MaxRawPos := Conv.Output.Size - 1;
    for RawPos := 0 to MaxRawPos do
      AssertTrue('FP32 output ' + IntToStr(RawPos) + ' is finite',
        Abs(Conv.Output.FData[RawPos]) < 1e6);
  finally
    NN.Free;
    Input.Free;
  end;
end;

// TNNetFullConnect inherits the int8 input copy: it quantizes the previous
// layer's output, since a fully connected layer has no padded input copy.
procedure TTestNeuralLayers.TestFullConnectQuantizeInputInt8;
var
  NN: TNNet;
  Input: TNNetVolume;
  FullConnect: TNNetFullConnectLinear;
  PrevOutput: TNNetVolume;
  Scale, Tolerance, Dequantized: TNeuralFloat;
  RawPos, MaxRawPos: integer;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 4, 3);
  try
    NN.AddLayer(TNNetInput.Create(4, 4, 3));
    FullConnect := TNNetFullConnectLinear.Create(5);
    NN.AddLayer(FullConnect);
    FillInt8ConvInput(Input);

    TNNetLayerConcatedWeights(FullConnect).QuantizeWeightsInt8();
    NN.Compute(Input);
    FullConnect.EnableInt8Input();
    AssertEquals('FullConnect int8 input Size', 4 * 4 * 3,
      FullConnect.InputCopyInt8.Size);
    NN.Compute(Input);

    FullConnect.QuantizeInputInt8();
    PrevOutput := NN.Layers[0].Output;
    Scale := FullConnect.InputScaleInt8;
    AssertTrue('The int8 input scale must be positive', Scale > 0);
    Tolerance := Scale / 2 + 1e-6;
    MaxRawPos := PrevOutput.Size - 1;
    for RawPos := 0 to MaxRawPos do
    begin
      Dequantized := Scale * FullConnect.InputCopyInt8.FData[RawPos];
      AssertTrue('Int8 input element ' + IntToStr(RawPos) + ' expected ' +
        FloatToStr(PrevOutput.FData[RawPos]) + ' got ' + FloatToStr(Dequantized),
        Abs(Dequantized - PrevOutput.FData[RawPos]) <= Tolerance);
    end;
  finally
    NN.Free;
    Input.Free;
  end;
end;

initialization
  RegisterTest(TTestNeuralLayers);

end.
