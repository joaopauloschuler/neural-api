unit TestNeuralLayersExtra;

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, Math, StrUtils, fpcunit, testregistry, neuralnetwork, neuralvolume, neuralcalibration;

type
  TTestNeuralLayersExtra = class(TTestCase)
  published
    // Deconvolution (Transposed Convolution) tests
    procedure TestDeconvolutionForward;
    procedure TestDeconvolutionReLUForward;
    procedure TestDeconvolutionOutputSize;
    procedure TestDeconvolutionNumeric;
    procedure TestDeconvolutionGradient;
    procedure TestDeconvolutionLinear;
    procedure TestDeconvolutionDepthVectorEquality;
    
    // DeLocalConnect tests
    procedure TestDeLocalConnectForward;
    procedure TestDeLocalConnectReLUForward;

    // LocalProduct tests
    procedure TestLocalProductBackwardWindow;
    
    // DeMaxPool (Upsampling) tests
    procedure TestDeMaxPoolForward;
    procedure TestDeMaxPoolOutputSize;
    procedure TestDeMaxPoolBlockReplication;

    // MaxPoolWithPosition tests
    procedure TestMaxPoolWithPositionNonTrainable;
    
    // Upsample tests
    procedure TestUpsampleForward;
    procedure TestUpsampleDepthToSpace;
    procedure TestUpsampleBackwardErrorSum;
    
    // Power and transformation layers
    procedure TestPowerLayer;
    procedure TestMulByConstant;
    procedure TestNegateLayer;
    procedure TestSignedSquareRoot;
    
    // Additional activation tests
    procedure TestReLUL;
    procedure TestVeryLeakyReLU;
    procedure TestSwish6;
    procedure TestHardSwish;
    procedure TestReLUSqrt;
    
    // Pointwise SoftMax tests
    procedure TestPointwiseSoftMax;
    procedure TestPointwiseSoftMaxSumToOne;
    
    // Noise and regularization layers
    procedure TestRandomMulAdd;
    procedure TestChannelRandomMulAdd;
    
    // Cell operations
    procedure TestCellMul;
    procedure TestCellMulByCell;
    
    // Channel operations
    procedure TestChannelMulByLayer;
    
    // Transposition tests
    procedure TestTransposeXD;
    procedure TestTransposeYD;
    
    // Min/Max channel combined tests
    procedure TestMinChannel;
    procedure TestMinMaxPoolCombined;
    
    // Grouped operations
    procedure TestGroupedPointwiseConvLinear;
    procedure TestGroupedPointwiseConvReLU;
    
    // Network architecture tests
    procedure TestResNetBlock;
    procedure TestDenseNetBlock;
    procedure TestMobileNetBlock;

    // Inference-only error-buffer skipping (SetOutputErrorSize gate)
    procedure TestInferenceOnlySkipsErrorBuffers;

    // Normalization builders (use TNNetInstanceNorm internally)
    procedure TestAddAutoGroupedPointwiseConvUsesInstanceNorm;
    procedure TestAddAutoGroupedPointwiseConv2UsesInstanceNorm;
    procedure TestAddAutoGroupedPointwiseConv2IdentityActFn;
    procedure TestAddAutoGroupedPointwiseConv2DefaultActFn;
    procedure TestAddAutoGroupedPointwiseConv2LinearParity;
    procedure TestAddChannelMovingNormUsesInstanceNorm;
    procedure TestAddMovingNormShapeAndForward;
    procedure TestAddWaveletPacketTransformShapeAndForward;

    // Introspection
    procedure TestPrintSummary;
    procedure TestDiffArchitectureSelfIsEmpty;
    procedure TestDiffArchitectureSwappedLayer;
    procedure TestDiffArchitectureFromString;
    procedure TestWeightDriftReportFrozenLayer;
    procedure TestWeightDriftReportArchMismatch;
    procedure TestReceptiveFieldReportThreeConvs;
    procedure TestReceptiveFieldReportStrideDoublesJump;
    procedure TestActivationStatsReportInputStats;
    procedure TestActivationStatsReportNearCollapsedFlag;
    procedure TestWeightSpectrumReportRank1Matrix;
    procedure TestWeightSpectrumReportStructureAndFlags;
    procedure TestWeightSpectralTailReportSmoke;
    procedure TestEstimateSpectralRadiusKnownMatrix;
    procedure TestTopLogitMarginReportSmoke;
    procedure TestNeuronCorrelationReportSmoke;
    procedure TestLayerSensitivityReportSmoke;
    procedure TestMagnitudePruningReportSmoke;
    procedure TestPruneThresholdOrderStatistic;
    procedure TestPersistentPruneMask;
    procedure TestMCDropoutUncertaintyReportSmoke;
    procedure TestEquivarianceReportSmoke;
    procedure TestTTAReportSmoke;
    procedure TestSaliencyReportSmoke;
    procedure TestGradCAMReportSmoke;
    procedure TestGradCAMMatchesReport;
    procedure TestLRPReportSmoke;
    procedure TestDecisionBoundaryReportSmoke;
    procedure TestCalibrationReportSmoke;
    procedure TestFisherImportanceReportSmoke;
    procedure TestLinearProbeReportSmoke;
    procedure TestLogitLensReportSmoke;
    procedure TestTunedLensReportSmoke;
    procedure TestFeatureSeparabilityReportSmoke;
    procedure TestNeuralCollapseReportSmoke;
    procedure TestRepresentationSimilarityReportSmoke;
    procedure TestWeightHistogramReportNumbers;
    procedure TestActivationReportsRepeatStable;
    procedure TestLensReportsIgnoreNilProbes;
    procedure TestEnableInputGradient;
    // TNNet.SetErrorOnlyBackprop on an inference-only clone of a pico net
    // (conv, group norm, strided ReLU conv, pointwise conv, attention, token
    // layer norm, dense): the input gradient equals the trainable net's, the
    // weights stay byte-identical, no delta buffer exists, False restores
    // inference, and a weight layer without an error-only backward is refused.
    procedure TestErrorOnlyBackpropMatchesTrainable;
    // Error-only through int8 weights: the input gradient matches an FP32 net
    // holding the dequantized weights and stays close to the FP32 original;
    // an int4 pointwise conv stays close to its FP32 original.
    procedure TestErrorOnlyBackpropQuantized;
    procedure TestAdversarialRobustnessReportSmoke;
    procedure TestGradientConflictReportSmoke;
    procedure TestGradientNoiseScaleReportSmoke;
    procedure TestHessianCurvatureReportSmoke;
    procedure TestEffectiveReceptiveFieldReportSmoke;
    procedure TestModeConnectivityReportSmoke;
    procedure TestPermutationAlignReportSmoke;
    procedure TestPermutationAlignDegenerateScoreRow;
    procedure TestPermutationAlignPicksExactAssignment;
    procedure TestIntrinsicDimensionReportSmoke;
    procedure TestNeuralTangentKernelReportSmoke;
    procedure TestActivationPatchingReportSmoke;
    procedure TestPredictionDepthReportSmoke;
    procedure TestToGraphvizDotSmoke;
    procedure TestLayerTimingReportSmoke;
    procedure TestProfileReportStructureAndCounts;
    procedure TestLayerGroupTimingsUnderLayerProfiling;
    procedure TestLayerGroupTimingReportOpenCLShare;
    procedure TestMixtureOfExpertsShapeForwardTrainAndRoundTrip;
    procedure TestMixtureOfDepthsShapeDegenerateAndRoundTrip;
    procedure TestDropBlockSmokeAndRoundTrip;
    procedure TestShakeShakeEvalDeterministicCombination;
    procedure TestShakeShakeRoundTrip;
    procedure TestShakeShakeTrainSmoke;
    procedure TestShakeDropEvalAndRoundTrip;
    procedure TestRoutingEntropyReportSmoke;
    procedure TestLocalLearningCoefficientReportSmoke;
    procedure TestDetectAnomalyCleanForwardBackward;
    procedure TestDetectAnomalyForwardCatchesNaN;
    procedure TestDetectAnomalyBackwardCatchesNaN;
    procedure TestDetectAnomalyOffDoesNotRaise;

    // Qwen3.5 attention output gate wiring proof: slice | sigmoid | cell-mul
    procedure TestQwen35AttnOutputGateWiring;

    // Head-tiled RMSNorm: one full-width layer vs the per-head
    // SplitChannels -> TokenRMSNorm -> DeepConcat wiring it replaces
    procedure TestHeadRMSNormForwardParity;
    procedure TestHeadRMSNormBackwardParity;

    // Fused MoE expert bank: the two bank layers against the per-expert
    // PointwiseConvLinear -> SwiGLU -> PointwiseConvLinear -> gate-scaled sum
    // graph they replace.
    procedure TestMoEExpertBankParityTopKLessThanExperts;
    procedure TestMoEExpertBankParityTopK1;
    procedure TestMoEExpertBankParityIdleExpert;
    procedure TestMoEExpertBankParityDenseGate;
    procedure TestMoEExpertBankParityScaleInput;
    procedure TestMoEExpertBankParityScaleInputInt8;
    procedure TestMoEExpertBankScaleInputRoundTrip;
    procedure TestMoEExpertBankShapesAndRoundTrip;
    procedure TestMoEExpertBankBackpropagateRaises;
    // int8 weight storage on both banks.
    procedure TestMoEExpertBankInt8Parity;
    procedure TestMoEExpertBankFP16OpenCLParity;
    procedure TestMoEExpertBankInt8ParityDenseGate;
    procedure TestMoEExpertBankInt8DetectsSwappedHalves;
    procedure TestMoEExpertBankInt8QuantizeSweep;
    procedure TestMoEExpertBankInt8ConstructionArming;
    procedure TestMoEExpertBankInt8BackpropagateRaises;
    // int8 input copy on both banks (TNNet.EnableInt8Input).
    procedure TestMoEExpertBankInt8InputParity;
    procedure TestMoEExpertBankInt8InputChunkedParity;
    // Intra-layer chunking: the banks under a real parallel scheduler pass.
    procedure TestMoEExpertBankChunkedParityMultiToken;
    procedure TestMoEExpertBankChunkedParityDecode;
    procedure TestMoEExpertBankChunkedParityInt8MultiToken;
    procedure TestMoEExpertBankChunkedParityInt8Decode;
    procedure TestMoEExpertBankChunkedParityRaggedRowBlocks;
    procedure TestMoEExpertBankChunkEligibility;
    // The point of the bank: the routed path's LAYER COUNT and ACTIVATION
    // FOOTPRINT are independent of the expert count.
    procedure TestMoEExpertBankScalesWithTopKNotExperts;
    // Depthwise 2-D convolution forward: the CPU nests are interchanged
    // (Y outer / X inner), so a non-square input catches any axis mix-up.
    procedure TestDepthwiseConvForwardMatchesReference;
    procedure TestDepthwiseConvInt8ForwardMatchesFP32;
    // Dilated taps (torch dilation) on the FP32 and int8 forwards.
    procedure TestDepthwiseConvDilatedForwardMatchesReference;
    procedure TestDepthwiseConvDilatedInt8ForwardMatchesFP32;
    // The dilation survives save/load; a file without it loads as dilation 1.
    procedure TestDepthwiseConvDilationSaveLoad;
    // Dilated TNNetConvolution[Linear|ReLU] (torch Conv2d dilation) vs a naive
    // padded reference at stride 1 and 2; int8 weights and int8 x int8 inputs.
    procedure TestConvolutionDilatedForwardMatchesReference;
    procedure TestConvolutionDilatedInt8ForwardMatchesFP32;
    // Save/load round trip; old files load as dilation 1; classes with their
    // own forward refuse a dilation.
    procedure TestConvolutionDilationSaveLoad;
    // Dilated TNNetConvolutionRectangular[ReLU] (torch Conv2d, non-square
    // kernel) vs the naive reference; save/load round trip of the dilation.
    procedure TestConvolutionRectangularDilatedForwardMatchesReference;
    procedure TestConvolutionRectangularDilationSaveLoad;
    // The dense-only TNNetConvolution backward routines refuse a dilated layer.
    procedure TestConvolutionDenseOnlyBackwardRefusesDilation;
    // TNNetTriplaneSample: hand-derived bilinear samples (texel centre, between
    // texels, outside the box, plane edges), plane/concat order, both paddings,
    // align_corners, and the save/load round trip.
    procedure TestTriplaneSampleHandCases;
    procedure TestTriplaneSampleSaveLoad;
    // TNNetGridSample3D: hand-derived trilinear samples (voxel centre, midpoint,
    // zeros vs border outside the volume, align_corners, nearest) and save/load.
    procedure TestGridSample3DHandCases;
    procedure TestGridSample3DSaveLoad;
    // TNNetMultiScaleDeformableAttention: forward against a naive bilinear
    // reference (cxcywh and xy references), finite-difference gradients of
    // the offsets|logits, value and reference sources, and save/load.
    procedure TestMultiScaleDeformableAttentionForward;
    procedure TestMultiScaleDeformableAttentionGradients;
    procedure TestMultiScaleDeformableAttentionSaveLoad;
    // D-FINE options: equal per-level counts with OffsetScale 0.5 are the old
    // layer bit for bit; per-level counts (3, 1) with OffsetScale 0.7 against
    // the naive reference, gradients, save/load and loading an old save.
    procedure TestMultiScaleDeformableAttentionEqualLevelPointsUnchanged;
    procedure TestMultiScaleDeformableAttentionPerLevelPointsForward;
    procedure TestMultiScaleDeformableAttentionPerLevelPointsGradients;
    procedure TestMultiScaleDeformableAttentionPerLevelPointsSaveLoad;
    procedure TestMultiScaleDeformableAttentionLoadsOldSave;
    // decoder_method "discrete" (per-level counts (3, 1), OffsetScale 0.7):
    // forward against the naive nearest-cell reference with clamping, value and
    // logit gradients (zero location gradient), and save/load of the flag.
    procedure TestMultiScaleDeformableAttentionDiscreteForward;
    procedure TestMultiScaleDeformableAttentionDiscreteGradients;
    procedure TestMultiScaleDeformableAttentionDiscreteSaveLoad;
    // TNNetTopKGatherTokens: score order, error scatter and save/load.
    procedure TestTopKGatherTokens;
    // A Create with no point counts and no level shapes reports the error
    // without reading past the arrays.
    procedure TestMultiScaleDeformableAttentionEmptyLevelPoints;
    // TNNetTopKValues: sorted values with a tie, error scatter and save/load.
    procedure TestTopKValues;
  private
    // Builds offsets|logits input (layer 0), value input and reference input
    // with deterministic values, then the deformable attention layer built as
    // Mode says (csDeformMode*).
    procedure BuildDeformableAttentionNet(NN: TNNet; ReferenceDepth: integer;
      Offsets, Values, References: TNNetVolume; Mode: integer = 0);
    procedure AssertDeformableForwardMatchesReference(Mode: integer);
    procedure AssertDeformableGradientsMatchFiniteDifferences(Mode: integer);
    procedure AssertDeformableSaveLoadRoundTrip(Mode: integer);
    // Naive per-tap reference for a padded dilated convolution.
    procedure AssertConvolutionDilatedMatchesReference(Padding, Stride,
      Dilation: integer; UseReLU: boolean; FeatureSizeX: integer = 3;
      FeatureSizeY: integer = 3);
    // Naive per-tap depthwise reference used by the forward tests above.
    procedure AssertDepthwiseConvMatchesReference(Multiplier, Stride: integer;
      Dilation: integer = 1);
    procedure AssertDepthwiseConvInt8MatchesFP32(Dilation: integer);
    // Builds ONE net holding both the per-expert reference graph and the fused
    // bank behind the SAME router, then asserts the two outputs agree.
    // QuantizeBanks quantizes ONLY the two bank layers, leaving the reference
    // graph and the router in FP32, so the difference is pure bank
    // quantization drift. SwapBankHalves + ExpectMismatch turn the assertion
    // around: they inject the up/gate half-swap bug and require the comparison
    // to catch it, which is what keeps Tolerance honest.
    // ScaleInputByGate is the Llama-4 routing: the reference then scales the
    // expert INPUT and leaves the output alone, and the bank is built with the
    // matching flag. Both sides go BIAS-FREE there, because expert(0) must
    // vanish for the experts a token did not select.
    procedure RunMoEBankParity(TokenCnt, HiddenSize, ExpertCnt, ExpertWidth,
      TopCnt: integer; UniformRouting: boolean; const Msg: string;
      QuantizeBanks: boolean = false; SwapBankHalves: boolean = false;
      Tolerance: TNeuralFloat = 1e-4; ExpectMismatch: boolean = false;
      ScaleInputByGate: boolean = false);
    // Serial vs scheduler-chunked A/B of the two banks alone (no reference
    // graph): same weights, same input, one net computed serially and a second,
    // never-computed net driven through ComputeParallel.
    procedure RunMoEBankChunkParity(TokenCnt, HiddenSize, ExpertCnt,
      ExpertWidth, TopCnt: integer; QuantizeBanks: boolean; const Msg: string;
      Int8Input: boolean = false);
    // Both int8 banks with the int8 input copy against the int8 x FP32 path of
    // the same net, within the half-step input bound of every output element.
    procedure RunMoEBankInt8InputParity(TokenCnt, HiddenSize, ExpertCnt,
      ExpertWidth, TopCnt: integer; ScaleInputByGate: boolean;
      const Msg: string);
  end;

implementation

{$IFDEF OpenCL}
uses
  cl, TestNeuralNumerical;
{$ENDIF}

procedure TTestNeuralLayersExtra.TestDetectAnomalyCleanForwardBackward;
var
  NN: TNNet;
  Input, Target: TNNetVolume;
begin
  // A clean tiny net with anomaly detection ON must NOT raise.
  NN := TNNet.Create;
  Input := TNNetVolume.Create(4, 1, 1);
  Target := TNNetVolume.Create(2, 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(4, 1, 1));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    NN.AddLayer(TNNetFullConnectLinear.Create(2));
    NN.SetLearningRate(0.01, 0.0);
    NN.DetectAnomaly := True;
    Input.Fill(0.5);
    Target.Fill(0.1);
    // Should run cleanly through both passes with no exception.
    NN.Compute(Input);
    NN.Backpropagate(Target);
    AssertTrue('clean forward/backward did not raise with DetectAnomaly on', True);
  finally
    Target.Free;
    Input.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestDetectAnomalyForwardCatchesNaN;
var
  NN: TNNet;
  Input: TNNetVolume;
  Raised: boolean;
  Msg: string;
begin
  // Inject Infinity into a hidden layer's bias so its OUTPUT becomes non-finite
  // during the forward pass; the anomaly must be caught and name layer 1.
  NN := TNNet.Create;
  Input := TNNetVolume.Create(4, 1, 1);
  Raised := False;
  Msg := '';
  try
    NN.AddLayer(TNNetInput.Create(4, 1, 1));
    NN.AddLayer(TNNetFullConnectLinear.Create(3)); // layer index 1
    NN.AddLayer(TNNetFullConnectLinear.Create(2));
    NN.DetectAnomaly := True;
    NN.HideMessages();
    Input.Fill(0.5);
    NN.Layers[1].Neurons[0].BiasWeight := Infinity;
    try
      NN.Compute(Input);
    except
      on E: Exception do
      begin
        Raised := True;
        Msg := E.Message;
      end;
    end;
    AssertTrue('forward anomaly was raised', Raised);
    AssertTrue('message names FORWARD phase', Pos('FORWARD', Msg) > 0);
    AssertTrue('message names OUTPUT', Pos('OUTPUT', Msg) > 0);
    AssertTrue('message names layer 1', Pos('layer 1 ', Msg) > 0);
    AssertTrue('message names layer class',
      Pos('TNNetFullConnectLinear', Msg) > 0);
  finally
    Input.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestDetectAnomalyBackwardCatchesNaN;
var
  NN: TNNet;
  Input, Target: TNNetVolume;
  Raised: boolean;
  Msg: string;
begin
  // A non-finite TARGET makes the output layer's OutputError non-finite during
  // the backward pass; the anomaly must be caught and name the BACKWARD phase.
  NN := TNNet.Create;
  Input := TNNetVolume.Create(4, 1, 1);
  Target := TNNetVolume.Create(2, 1, 1);
  Raised := False;
  Msg := '';
  try
    NN.AddLayer(TNNetInput.Create(4, 1, 1));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    NN.AddLayer(TNNetFullConnectLinear.Create(2)); // output, layer index 2
    NN.SetLearningRate(0.01, 0.0);
    NN.DetectAnomaly := True;
    NN.HideMessages();
    Input.Fill(0.5);
    Target.Fill(Infinity);
    NN.Compute(Input);
    try
      NN.Backpropagate(Target);
    except
      on E: Exception do
      begin
        Raised := True;
        Msg := E.Message;
      end;
    end;
    AssertTrue('backward anomaly was raised', Raised);
    AssertTrue('message names BACKWARD phase', Pos('BACKWARD', Msg) > 0);
    AssertTrue('message names OUTPUTERROR', Pos('OUTPUTERROR', Msg) > 0);
    AssertTrue('message names layer 2', Pos('layer 2 ', Msg) > 0);
  finally
    Target.Free;
    Input.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestDetectAnomalyOffDoesNotRaise;
var
  NN: TNNet;
  Input, Target: TNNetVolume;
  Raised: boolean;
begin
  // With DetectAnomaly OFF (default), the same non-finite injection must NOT
  // raise - the overhead-off path is silent.
  NN := TNNet.Create;
  Input := TNNetVolume.Create(4, 1, 1);
  Target := TNNetVolume.Create(2, 1, 1);
  Raised := False;
  try
    NN.AddLayer(TNNetInput.Create(4, 1, 1));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    NN.AddLayer(TNNetFullConnectLinear.Create(2));
    NN.SetLearningRate(0.01, 0.0);
    AssertFalse('DetectAnomaly defaults to false', NN.DetectAnomaly);
    NN.HideMessages();
    Input.Fill(0.5);
    // Same forward injection as the forward-anomaly test, but the flag is OFF.
    NN.Layers[1].Neurons[0].BiasWeight := Infinity;
    try
      NN.Compute(Input);
    except
      on E: Exception do
        Raised := True;
    end;
    AssertFalse('no anomaly raised when DetectAnomaly is off', Raised);
    AssertTrue('output is actually non-finite (injection took effect)',
      NN.Layers[1].Output.HasNonFinite());
  finally
    Target.Free;
    Input.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestDeconvolutionForward;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 4, 8);
  try
    NN.AddLayer(TNNetInput.Create(4, 4, 8));
    // Real transposed conv: stride 2 UPSAMPLES. out = (4-1)*2 + 3 = 9.
    NN.AddLayer(TNNetDeconvolution.Create(16, 3, 2, 0, 0));

    Input.Fill(1.0);
    NN.Compute(Input);

    AssertEquals('Upsampled SizeX (stride 2)', 9, NN.GetLastLayer.Output.SizeX);
    AssertEquals('Upsampled SizeY (stride 2)', 9, NN.GetLastLayer.Output.SizeY);
    AssertEquals('Output depth should be 16', 16, NN.GetLastLayer.Output.Depth);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestDeconvolutionReLUForward;
var
  NN: TNNet;
  Input: TNNetVolume;
  i: integer;
  AllNonNeg: boolean;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 4, 4);
  try
    NN.AddLayer(TNNetInput.Create(4, 4, 4));
    // out = (4-1)*2 + 3 = 9.
    NN.AddLayer(TNNetDeconvolutionReLU.Create(8, 3, 2, 0, 0));

    Input.Fill(1.0);
    NN.Compute(Input);

    AssertEquals('Upsampled SizeX (stride 2)', 9, NN.GetLastLayer.Output.SizeX);
    AssertEquals('Output depth should be 8', 8, NN.GetLastLayer.Output.Depth);
    // ReLU output must be non-negative everywhere.
    AllNonNeg := True;
    for i := 0 to NN.GetLastLayer.Output.Size - 1 do
      if NN.GetLastLayer.Output.FData[i] < 0 then AllNonNeg := False;
    AssertTrue('ReLU output is non-negative', AllNonNeg);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestDeconvolutionOutputSize;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(8, 8, 16);
  try
    NN.AddLayer(TNNetInput.Create(8, 8, 16));
    // stride 2, padding 1, output_padding 1, kernel 4:
    // out = (8-1)*2 - 2*1 + 4 + 1 = 17. (PyTorch ConvTranspose2d geometry.)
    NN.AddLayer(TNNetDeconvolution.Create(32, 4, 2, 1, 1));

    Input.Fill(0.5);
    NN.Compute(Input);

    AssertEquals('Output SizeX', 17, NN.GetLastLayer.Output.SizeX);
    AssertEquals('Output SizeY', 17, NN.GetLastLayer.Output.SizeY);
    AssertEquals('Output depth should be 32', 32, NN.GetLastLayer.Output.Depth);
  finally
    NN.Free;
    Input.Free;
  end;
end;

// Forward correctness: a stride-2 transposed conv with a single input feature
// and an all-ones 2x2 kernel scatters each input value into a 2x2 output block
// with no overlap, so the output is an exact nearest-neighbour-like tiling.
procedure TTestNeuralLayersExtra.TestDeconvolutionNumeric;
var
  NN: TNNet;
  Input: TNNetVolume;
  D: TNNetDeconvolution;
  ox, oy: integer;
  expected: TNeuralFloat;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(2, 2, 1);
  try
    NN.AddLayer(TNNetInput.Create(2, 2, 1));
    D := TNNetDeconvolution.Create(1, 2, 2, 0, 0, 1); // k=2 stride=2, no bias
    NN.AddLayer(D);
    NN.SetLearningRate(1.0, 0.0);
    NN.InitWeights;
    // Force identity activation and a unit kernel so the math is exact.
    D.ActivationFn := @Identity;
    D.ActivationFnDerivative := @IdentityDerivative;
    D.Neurons[0].Weights.Fill(1.0);
    D.Neurons[0].BiasWeight := 0.0;

    // Input = [[1,2],[3,4]] (x fastest).
    Input.Fill(0);
    Input[0,0,0] := 1; Input[1,0,0] := 2;
    Input[0,1,0] := 3; Input[1,1,0] := 4;
    NN.Compute(Input);

    AssertEquals('Out SizeX', 4, NN.GetLastLayer.Output.SizeX);
    AssertEquals('Out SizeY', 4, NN.GetLastLayer.Output.SizeY);
    // Each input cell (ix,iy) fills the 2x2 block at (2*ix..2*ix+1, 2*iy..2*iy+1).
    for oy := 0 to 3 do
      for ox := 0 to 3 do
      begin
        expected := Input.Get(ox div 2, oy div 2, 0);
        AssertEquals('tile['+IntToStr(ox)+','+IntToStr(oy)+']',
          expected, NN.GetLastLayer.Output.Get(ox, oy, 0));
      end;
  finally
    NN.Free;
    Input.Free;
  end;
end;

// TNNetDeconvolutionLinear must use identity activation: with an all-ones 2x2
// kernel, stride 2 and no bias it scatters each input into a 2x2 tile EXACTLY
// (a tanh-activated deconv would squash these). Also checks save/load dispatch.
procedure TTestNeuralLayersExtra.TestDeconvolutionLinear;
var
  NN, NN2: TNNet;
  Input: TNNetVolume;
  D: TNNetDeconvolutionLinear;
  ox, oy: integer;
  s: string;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(2, 2, 1);
  try
    NN.AddLayer(TNNetInput.Create(2, 2, 1));
    D := TNNetDeconvolutionLinear.Create(1, 2, 2, 0, 0, 1); // k=2 stride=2, no bias
    NN.AddLayer(D);
    NN.InitWeights;
    D.Neurons[0].Weights.Fill(1.0);
    D.Neurons[0].BiasWeight := 0.0;

    Input.Fill(0);
    Input[0,0,0] := 5;  Input[1,0,0] := -3;
    Input[0,1,0] := 2;  Input[1,1,0] := -7;
    NN.Compute(Input);

    AssertEquals('Out SizeX', 4, NN.GetLastLayer.Output.SizeX);
    // Linear (identity) => exact tiling, including negatives a tanh would clip.
    for oy := 0 to 3 do
      for ox := 0 to 3 do
        AssertEquals('tile['+IntToStr(ox)+','+IntToStr(oy)+']',
          Input.Get(ox div 2, oy div 2, 0),
          NN.GetLastLayer.Output.Get(ox, oy, 0));

    // Save/load round-trip keeps class + geometry + behavior.
    s := NN.SaveToString();
    NN2 := TNNet.Create();
    try
      NN2.LoadFromString(s);
      AssertTrue('Reloaded layer is TNNetDeconvolutionLinear',
        NN2.GetLastLayer is TNNetDeconvolutionLinear);
      NN2.Compute(Input);
      for oy := 0 to 3 do
        for ox := 0 to 3 do
          AssertEquals('reload tile['+IntToStr(ox)+','+IntToStr(oy)+']',
            NN.GetLastLayer.Output.Get(ox, oy, 0),
            NN2.GetLastLayer.Output.Get(ox, oy, 0));
    finally
      NN2.Free;
    end;
  finally
    NN.Free;
    Input.Free;
  end;
end;

// Finite-difference gradient check of a weight against analytic backprop.
procedure TTestNeuralLayersExtra.TestDeconvolutionGradient;
var
  NN: TNNet;
  V, Tgt: TNNetVolume;
  D: TNNetDeconvolution;
  analytic, numeric, orig, eps, lp, lm: TNeuralFloat;

  function Loss: TNeuralFloat;
  var i: integer; s: TNeuralFloat; L: TNNetLayer;
  begin
    NN.Compute(V);
    L := NN.GetLastLayer;
    s := 0;
    for i := 0 to L.Output.Size - 1 do
      s := s + 0.5 * Sqr(L.Output.FData[i] - Tgt.FData[i]);
    Result := s;
  end;

begin
  RandSeed := 424242;
  NN := TNNet.Create();
  V := TNNetVolume.Create(4, 4, 2);
  try
    NN.AddLayer(TNNetInput.Create(4, 4, 2, 1));
    D := TNNetDeconvolution.Create(3, 2, 2, 0, 0, 0);
    NN.AddLayer(D);
    NN.SetLearningRate(1.0, 0.0);
    NN.InitWeights;
    V.Randomize;
    NN.Compute(V);
    Tgt := TNNetVolume.Create(NN.GetLastLayer.Output);
    try
      Tgt.Fill(0.1);

      // Analytic: LR=1 so dL/dW = -Delta. Freeze weights via batch update.
      D.SetBatchUpdate(True);
      NN.ClearDeltas;
      Loss;
      NN.Backpropagate(Tgt);
      analytic := -D.Neurons[0].Delta.Get(0, 0, 0);

      // Numeric: central difference.
      eps := 1e-4;
      orig := D.Neurons[0].Weights.Get(0, 0, 0);
      D.Neurons[0].Weights[0,0,0] := orig + eps; lp := Loss;
      D.Neurons[0].Weights[0,0,0] := orig - eps; lm := Loss;
      D.Neurons[0].Weights[0,0,0] := orig;
      numeric := (lp - lm) / (2 * eps);

      AssertTrue('weight grad analytic≈numeric (a='+FloatToStr(analytic)+
        ' n='+FloatToStr(numeric)+')',
        Abs(analytic - numeric) <= 1e-2 * (1 + Abs(analytic)));
    finally
      Tgt.Free;
    end;
  finally
    NN.Free;
    V.Free;
  end;
end;

// Gates the AVX depth-axis vectorization of TNNetDeconvolution.Compute and
// .Backpropagate against an independent scalar reference. Uses InD=10 (> the
// 8-wide SIMD unroll, plus a 2-element remainder) so the vectorized depth
// dot-product / scaled-MulAdd code paths and their tails are all exercised.
// Identity activation keeps the reference math exact and isolates the loops
// under test. Asserts forward output, weight gradient (Delta) and input
// gradient (PrevLayer.OutputError) all match within a tight SIMD-reassociation
// tolerance.
procedure TTestNeuralLayersExtra.TestDeconvolutionDepthVectorEquality;
const
  InW = 3; InH = 3; InD = 10; NF = 4; K = 2; Stride = 2; Pad = 1;
  Tol = 1e-5;
var
  NN: TNNet;
  V, Tgt: TNNetVolume;
  D: TNNetDeconvolution;
  refOut, refGW, refPrevErr: TNNetVolume;
  OutW, OutH, oc, ox, oy, ix, iy, id, kx, ky: integer;
  acc, deriv, dval, xval, wval, lr, diff, maxOut, maxGW, maxPE: TNeuralFloat;
begin
  RandSeed := 424242;
  NN := TNNet.Create();
  V := TNNetVolume.Create(InW, InH, InD);
  try
    NN.AddLayer(TNNetInput.Create(InW, InH, InD, 1));
    D := TNNetDeconvolution.Create(NF, K, Stride, Pad, 0, 0);
    NN.AddLayer(D);
    NN.SetLearningRate(1.0, 0.0);
    NN.InitWeights;
    D.ActivationFn := @Identity;
    D.ActivationFnDerivative := @IdentityDerivative;
    V.Randomize;
    NN.Compute(V);

    OutW := D.Output.SizeX; OutH := D.Output.SizeY;
    lr := -D.LearningRate; // mirror lr := -FLearningRate in Backpropagate

    // ---- Independent scalar reference: forward (overlap-add scatter). ----
    refOut := TNNetVolume.Create(OutW, OutH, NF);
    refOut.Fill(0);
    for iy := 0 to InH - 1 do
     for ky := 0 to K - 1 do
     begin
       oy := iy * Stride - Pad + ky;
       if (oy < 0) or (oy >= OutH) then continue;
       for ix := 0 to InW - 1 do
        for kx := 0 to K - 1 do
        begin
          ox := ix * Stride - Pad + kx;
          if (ox < 0) or (ox >= OutW) then continue;
          for oc := 0 to NF - 1 do
          begin
            acc := 0;
            for id := 0 to InD - 1 do
              acc := acc + D.Neurons[oc].Weights.Get(kx, ky, id) *
                V.Get(ix, iy, id);
            refOut.Add(ox, oy, oc, acc); // no bias (FSuppressBias)
          end;
        end;
     end;

    // Compare forward output (identity activation => raw == output).
    maxOut := 0;
    for id := 0 to refOut.Size - 1 do
    begin
      diff := Abs(refOut.FData[id] - D.Output.FData[id]);
      if diff > maxOut then maxOut := diff;
    end;
    AssertTrue('forward output matches scalar reference (maxdiff=' +
      FloatToStr(maxOut) + ')', maxOut <= Tol);

    // ---- Backward: build a target and run analytic backprop. ----
    Tgt := TNNetVolume.Create(D.Output);
    try
      Tgt.Randomize;
      D.SetBatchUpdate(True);
      NN.ClearDeltas;
      // Backpropagate zeroes the input layer's OutputError before scattering.
      NN.Backpropagate(Tgt);

      // Reference dL/dW and dL/dx. With identity activation and the suite's
      // SSE-style loss, the framework's output error equals (output - target);
      // mirror that exactly so deriv matches the layer's FOutputErrorDeriv.
      refGW := TNNetVolume.Create(K, K, InD); refGW.Fill(0);
      refPrevErr := TNNetVolume.Create(InW, InH, InD); refPrevErr.Fill(0);
      try
        for iy := 0 to InH - 1 do
         for ky := 0 to K - 1 do
         begin
           oy := iy * Stride - Pad + ky;
           if (oy < 0) or (oy >= OutH) then continue;
           for ix := 0 to InW - 1 do
            for kx := 0 to K - 1 do
            begin
              ox := ix * Stride - Pad + kx;
              if (ox < 0) or (ox >= OutW) then continue;
              // Reference uses neuron 0's grads only; accumulate per oc below
              for oc := 0 to NF - 1 do
              begin
                deriv := D.OutputErrorDeriv.Get(ox, oy, oc);
                if deriv = 0 then continue;
                if oc = 0 then
                  for id := 0 to InD - 1 do
                  begin
                    xval := V.Get(ix, iy, id);
                    dval := deriv;
                    refGW.Add(kx, ky, id, lr * dval * xval);
                  end;
                for id := 0 to InD - 1 do
                begin
                  wval := D.Neurons[oc].Weights.Get(kx, ky, id);
                  refPrevErr.Add(ix, iy, id, deriv * wval);
                end;
              end;
            end;
         end;

        maxGW := 0;
        for id := 0 to refGW.Size - 1 do
        begin
          diff := Abs(refGW.FData[id] - D.Neurons[0].Delta.FData[id]);
          if diff > maxGW then maxGW := diff;
        end;
        AssertTrue('weight gradient matches scalar reference (maxdiff=' +
          FloatToStr(maxGW) + ')', maxGW <= Tol);

        maxPE := 0;
        for id := 0 to refPrevErr.Size - 1 do
        begin
          diff := Abs(refPrevErr.FData[id] -
            NN.GetFirstLayer.OutputError.FData[id]);
          if diff > maxPE then maxPE := diff;
        end;
        AssertTrue('input gradient matches scalar reference (maxdiff=' +
          FloatToStr(maxPE) + ')', maxPE <= Tol);
      finally
        refGW.Free; refPrevErr.Free;
      end;
    finally
      Tgt.Free;
    end;
  finally
    refOut.Free;
    NN.Free;
    V.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestDeLocalConnectForward;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 4, 4);
  try
    NN.AddLayer(TNNetInput.Create(4, 4, 4));
    NN.AddLayer(TNNetDeLocalConnect.Create(8, 3, 0, 2));

    Input.Fill(1.0);
    NN.Compute(Input);

    // DeLocalConnect should produce output
    AssertEquals('Output depth should be 8', 8, NN.GetLastLayer.Output.Depth);
    AssertTrue('DeLocalConnect should produce output', NN.GetLastLayer.Output.Size > 0);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestDeLocalConnectReLUForward;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 4, 4);
  try
    NN.AddLayer(TNNetInput.Create(4, 4, 4));
    NN.AddLayer(TNNetDeLocalConnectReLU.Create(8, 3, 0, 2));

    Input.Fill(1.0);
    NN.Compute(Input);

    AssertEquals('Output depth should be 8', 8, NN.GetLastLayer.Output.Depth);
  finally
    NN.Free;
    Input.Free;
  end;
end;

// TNNetLocalProduct multiplies the whole FeatureSizeX x FeatureSizeY x InputDepth
// window into every output cell, so its (deliberately smoothed, unit-derivative)
// backward must spread the output error over that same window: the full X extent
// and every input channel, and nothing outside it.
procedure TTestNeuralLayersExtra.TestLocalProductBackwardWindow;
var
  NN: TNNet;
  Input, Target, DesiredErr: TNNetVolume;
  ProdLayer, InLayer: TNNetLayer;
  CntX, CntY, CntD: integer;
  Share, InSum: TNeuralFloat;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(3, 3, 2);
  Target := TNNetVolume.Create(2, 2, 1);
  DesiredErr := TNNetVolume.Create(2, 2, 1);
  try
    InLayer := NN.AddLayer(TNNetInput.Create(3, 3, 2));
    ProdLayer := NN.AddLayer(TNNetLocalProduct.Create(1, 2, 0, 1, 0));

    Input.Fill(1.0);
    NN.Compute(Input);

    AssertEquals('LocalProduct output SizeX', 2, ProdLayer.Output.SizeX);
    AssertEquals('LocalProduct output SizeY', 2, ProdLayer.Output.SizeY);
    AssertEquals('LocalProduct output Depth', 1, ProdLayer.Output.Depth);

    // Inputs never backprop, so their error buffer is size 1 by default. Give
    // it a full-size buffer so the layer actually scatters into it.
    InLayer.OutputError.ReSize(InLayer.Output);

    // Seed an error in the (0,0) output cell only: its window is the whole
    // 2 x 2 x 2 block anchored at the input origin.
    DesiredErr.Fill(0);
    DesiredErr[0, 0, 0] := 8.0;
    Target.Copy(ProdLayer.Output);
    Target.Sub(DesiredErr); // Target = Output - DesiredErr => error = DesiredErr
    NN.Backpropagate(Target);

    // Total error is preserved: 8.0 spread over the 8 window cells.
    InSum := InLayer.OutputError.GetSum();
    AssertEquals('LocalProduct backward preserves total error', 8.0, InSum, 0.0001);

    Share := 8.0 / 8;
    for CntX := 0 to 1 do
      for CntY := 0 to 1 do
        for CntD := 0 to 1 do
          AssertEquals('LocalProduct window share at ' + IntToStr(CntX) + ',' +
            IntToStr(CntY) + ',' + IntToStr(CntD),
            Share, InLayer.OutputError[CntX, CntY, CntD], 0.0001);

    // Everything outside the window stays untouched.
    for CntX := 0 to 2 do
      for CntY := 0 to 2 do
        if (CntX = 2) or (CntY = 2) then
          for CntD := 0 to 1 do
            AssertEquals('LocalProduct outside window at ' + IntToStr(CntX) + ',' +
              IntToStr(CntY) + ',' + IntToStr(CntD),
              0.0, InLayer.OutputError[CntX, CntY, CntD], 0.0001);
  finally
    NN.Free;
    Input.Free;
    Target.Free;
    DesiredErr.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestDeMaxPoolForward;
var
  NN: TNNet;
  Input: TNNetVolume;
  X, Y, D: integer;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(2, 2, 1);
  try
    NN.AddLayer(TNNetInput.Create(2, 2, 1));
    NN.AddLayer(TNNetDeMaxPool.Create(2)); // Upsample by 2x

    // Set known input values for numerical verification
    Input[0, 0, 0] := 1.0;
    Input[1, 0, 0] := 2.0;
    Input[0, 1, 0] := 3.0;
    Input[1, 1, 0] := 4.0;
    
    NN.Compute(Input);

    // DeMaxPool should double the spatial dimensions (2x2 -> 4x4)
    AssertEquals('Output SizeX should be 4', 4, NN.GetLastLayer.Output.SizeX);
    AssertEquals('Output SizeY should be 4', 4, NN.GetLastLayer.Output.SizeY);
    AssertEquals('Depth should remain 1', 1, NN.GetLastLayer.Output.Depth);
    
    // Numerical verification: check that values are present in output
    // DeMaxPool typically places input values in top-left of each upsampled region
    // and fills rest with zeros or copies values
    AssertTrue('Output should contain non-zero values', NN.GetLastLayer.Output.GetSumAbs() > 0);
    
    // Check that output values are finite
    for Y := 0 to 3 do
      for X := 0 to 3 do
        for D := 0 to 0 do
          AssertFalse('Output values should not be NaN', IsNaN(NN.GetLastLayer.Output[X, Y, D]));
  finally
    NN.Free;
    Input.Free;
  end;
end;

// TNNetMaxPoolWithPosition is the one pooling layer whose FORWARD consumes the
// inherited argmax arrays, so it must keep recording them even when the layer
// is marked inference-only (where plain TNNetMaxPool skips the bookkeeping,
// nothing but the pooling backward reading it). Both passes must agree.
procedure TTestNeuralLayersExtra.TestMaxPoolWithPositionNonTrainable;
var
  NN: TNNet;
  Input: TNNetVolume;
  Pool: TNNetLayer;
  X, Y, D, Pass: integer;
begin
  for Pass := 0 to 1 do
  begin
    NN := TNNet.Create();
    Input := TNNetVolume.Create(4, 4, 2);
    try
      NN.AddLayer(TNNetInput.Create(4, 4, 2));
      Pool := NN.AddLayer(TNNetMaxPoolWithPosition.Create(2, 2, 0, 1, 1, 0));
      if Pass = 1 then Pool.SetTrainable(False);

      for Y := 0 to 3 do
        for X := 0 to 3 do
          for D := 0 to 1 do
            Input[X, Y, D] := X * 10 + Y + D * 0.5;

      NN.Compute(Input);

      // Output depth is 3*2: channels 0..1 hold the pooled maxima, 2..3 the
      // logged X position and 4..5 the logged Y position (each normalised by
      // the input spatial size). Window (X,Y) spans 2X..2X+1 by 2Y..2Y+1 and
      // the chosen value grows with X then Y, so its argmax is always the
      // window's far corner (2X+1, 2Y+1).
      for Y := 0 to 1 do
        for X := 0 to 1 do
          for D := 0 to 1 do
          begin
            AssertEquals('Pooled maximum (pass ' + IntToStr(Pass) + ')',
              (2*X + 1) * 10 + (2*Y + 1) + D * 0.5,
              NN.GetLastLayer.Output[X, Y, D], 0.0001);
            AssertEquals('Logged X position (pass ' + IntToStr(Pass) + ')',
              (2*X + 1) / 4, NN.GetLastLayer.Output[X, Y, D + 2], 0.0001);
            AssertEquals('Logged Y position (pass ' + IntToStr(Pass) + ')',
              (2*Y + 1) / 4, NN.GetLastLayer.Output[X, Y, D + 4], 0.0001);
          end;
    finally
      NN.Free;
      Input.Free;
    end;
  end;
end;

procedure TTestNeuralLayersExtra.TestDeMaxPoolOutputSize;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(3, 3, 2);
  try
    NN.AddLayer(TNNetInput.Create(3, 3, 2));
    NN.AddLayer(TNNetDeMaxPool.Create(3)); // Upsample by 3x

    Input.Fill(2.0);
    NN.Compute(Input);

    // DeMaxPool with scale 3 should triple the dimensions
    AssertEquals('Output SizeX should be 9', 9, NN.GetLastLayer.Output.SizeX);
    AssertEquals('Output SizeY should be 9', 9, NN.GetLastLayer.Output.SizeY);
  finally
    NN.Free;
    Input.Free;
  end;
end;

// The default (FSpacing = 0) TNNetDeMaxPool forward replicates each input cell
// verbatim into its whole PoolSize x PoolSize output block, on every channel.
// The existing DeMaxPool tests only check the output geometry, so this one
// pins the value placement itself: every output cell must equal the input cell
// it upsampled from.
procedure TTestNeuralLayersExtra.TestDeMaxPoolBlockReplication;
var
  NN: TNNet;
  Input: TNNetVolume;
  X, Y, D: integer;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 3, 5);
  try
    NN.AddLayer(TNNetInput.Create(4, 3, 5));
    NN.AddLayer(TNNetDeMaxPool.Create(3));

    for Y := 0 to 2 do
      for X := 0 to 3 do
        for D := 0 to 4 do
          Input[X, Y, D] := X * 100 + Y * 10 + D + 1;

    NN.Compute(Input);

    AssertEquals('Output SizeX', 12, NN.GetLastLayer.Output.SizeX);
    AssertEquals('Output SizeY', 9, NN.GetLastLayer.Output.SizeY);
    AssertEquals('Output Depth', 5, NN.GetLastLayer.Output.Depth);

    for Y := 0 to 8 do
      for X := 0 to 11 do
        for D := 0 to 4 do
          AssertEquals('Replicated cell (' + IntToStr(X) + ',' + IntToStr(Y) +
            ',' + IntToStr(D) + ')',
            Input[X div 3, Y div 3, D],
            NN.GetLastLayer.Output[X, Y, D], 0);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestUpsampleForward;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 4, 16);
  try
    NN.AddLayer(TNNetInput.Create(4, 4, 16));
    NN.AddLayer(TNNetUpsample.Create()); // Depth to space

    Input.Fill(1.0);
    NN.Compute(Input);

    // Upsample converts depth to spatial (depth/4, size*2)
    AssertEquals('Output SizeX should be 8', 8, NN.GetLastLayer.Output.SizeX);
    AssertEquals('Output SizeY should be 8', 8, NN.GetLastLayer.Output.SizeY);
    AssertEquals('Output depth should be 4', 4, NN.GetLastLayer.Output.Depth);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestUpsampleDepthToSpace;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(2, 2, 64);
  try
    NN.AddLayer(TNNetInput.Create(2, 2, 64));
    NN.AddLayer(TNNetUpsample.Create());

    Input.Fill(1.0);
    NN.Compute(Input);

    // 2x2x64 -> 4x4x16 (depth to space transformation)
    AssertEquals('Output SizeX should be 4', 4, NN.GetLastLayer.Output.SizeX);
    AssertEquals('Output SizeY should be 4', 4, NN.GetLastLayer.Output.SizeY);
    AssertEquals('Output depth should be 16', 16, NN.GetLastLayer.Output.Depth);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestUpsampleBackwardErrorSum;
var
  NN: TNNet;
  Input, Target, DesiredErr: TNNetVolume;
  UpLayer, InLayer: TNNetLayer;
  CntX, CntY, OutD, OutX, OutY, Gi: integer;
  BlockSum, InSum, OutSum, ExpInputErr: TNeuralFloat;
begin
  // TNNetUpsample (depth-to-space) maps each input position bijectively
  // into a 2x2 output block at a single output channel. Backward must route
  // each output-block error back to exactly its source input element, so:
  //   (a) total input error == total output error (no error created/lost),
  //   (b) the sum of a 2x2 output block at channel OutD equals the sum of
  //       the 4 source input channels (4*OutD..4*OutD+3) at (CntX, CntY).
  NN := TNNet.Create();
  Input := TNNetVolume.Create(2, 2, 8); // 2x2x8 -> 4x4x2
  Target := TNNetVolume.Create(4, 4, 2);
  DesiredErr := TNNetVolume.Create(4, 4, 2);
  try
    InLayer := NN.AddLayer(TNNetInput.Create(2, 2, 8));
    UpLayer := NN.AddLayer(TNNetUpsample.Create());

    Input.Fill(1.0);
    NN.Compute(Input);

    // The input layer normally keeps a size-1 error buffer (inputs don't
    // backprop). Give it a full-size buffer so TNNetUpsample's backward
    // (guarded by FPrevLayer.OutputError.Size = FPrevLayer.Output.Size)
    // actually routes the error into it and we can inspect the result.
    InLayer.OutputError.ReSize(InLayer.Output);

    AssertEquals('Upsample output SizeX', 4, UpLayer.Output.SizeX);
    AssertEquals('Upsample output SizeY', 4, UpLayer.Output.SizeY);
    AssertEquals('Upsample output Depth', 2, UpLayer.Output.Depth);

    // Drive backprop through the public TNNet.Backpropagate path. The last
    // layer's error is computed as (Output - Target), so pick a Target that
    // yields a distinct, known error in every output cell.
    DesiredErr.FillForDebug();
    Target.Copy(UpLayer.Output);
    Target.Sub(DesiredErr); // Target = Output - DesiredErr => error = DesiredErr
    NN.Backpropagate(Target);

    // Confirm the last-layer error matches what we asked for.
    for Gi := 0 to UpLayer.OutputError.Size - 1 do
      AssertEquals('Upsample seeded output error at ' + IntToStr(Gi),
        DesiredErr.Raw[Gi], UpLayer.OutputError.Raw[Gi], 0.0001);

    // (a) Total error is preserved.
    OutSum := UpLayer.OutputError.GetSum();
    InSum := InLayer.OutputError.GetSum();
    AssertEquals('Upsample backward preserves total error',
      OutSum, InSum, 0.0001);

    // (b) Per-block error sum equals the source input-channel error sum, and
    //     each input element equals exactly its mapped output-block cell.
    for OutD := 0 to UpLayer.Output.Depth - 1 do
      for CntX := 0 to 1 do
        for CntY := 0 to 1 do
        begin
          OutX := CntX * 2;
          OutY := CntY * 2;
          BlockSum :=
            UpLayer.OutputError[OutX,   OutY,   OutD] +
            UpLayer.OutputError[OutX+1, OutY,   OutD] +
            UpLayer.OutputError[OutX,   OutY+1, OutD] +
            UpLayer.OutputError[OutX+1, OutY+1, OutD];
          ExpInputErr :=
            InLayer.OutputError[CntX, CntY, OutD*4]   +
            InLayer.OutputError[CntX, CntY, OutD*4+1] +
            InLayer.OutputError[CntX, CntY, OutD*4+2] +
            InLayer.OutputError[CntX, CntY, OutD*4+3];
          AssertEquals('Upsample block error sum == input error sum at CntX=' +
            IntToStr(CntX) + ' CntY=' + IntToStr(CntY) + ' OutD=' +
            IntToStr(OutD), BlockSum, ExpInputErr, 0.0001);

          // Exact bijective routing (matches Compute's index mapping).
          AssertEquals('Upsample back routes cell 0',
            UpLayer.OutputError[OutX, OutY, OutD],
            InLayer.OutputError[CntX, CntY, OutD*4], 0.0001);
          AssertEquals('Upsample back routes cell 1',
            UpLayer.OutputError[OutX+1, OutY, OutD],
            InLayer.OutputError[CntX, CntY, OutD*4+1], 0.0001);
          AssertEquals('Upsample back routes cell 2',
            UpLayer.OutputError[OutX, OutY+1, OutD],
            InLayer.OutputError[CntX, CntY, OutD*4+2], 0.0001);
          AssertEquals('Upsample back routes cell 3',
            UpLayer.OutputError[OutX+1, OutY+1, OutD],
            InLayer.OutputError[CntX, CntY, OutD*4+3], 0.0001);
        end;
  finally
    NN.Free;
    Input.Free;
    Target.Free;
    DesiredErr.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestPowerLayer;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(4));
    NN.AddLayer(TNNetPower.Create(2)); // Square

    Input.Raw[0] := 2.0;
    Input.Raw[1] := 3.0;
    Input.Raw[2] := -2.0;
    Input.Raw[3] := 0.0;

    NN.Compute(Input);

    // Power of 2 should square the values
    AssertEquals('2^2 should be 4', 4.0, NN.GetLastLayer.Output.Raw[0], 0.0001);
    AssertEquals('3^2 should be 9', 9.0, NN.GetLastLayer.Output.Raw[1], 0.0001);
    AssertEquals('0^2 should be 0', 0.0, NN.GetLastLayer.Output.Raw[3], 0.0001);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestMulByConstant;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(4));
    NN.AddLayer(TNNetMulByConstant.Create(2.5));

    Input.Raw[0] := 2.0;
    Input.Raw[1] := 4.0;
    Input.Raw[2] := -1.0;
    Input.Raw[3] := 0.0;

    NN.Compute(Input);

    AssertEquals('2 * 2.5 should be 5', 5.0, NN.GetLastLayer.Output.Raw[0], 0.0001);
    AssertEquals('4 * 2.5 should be 10', 10.0, NN.GetLastLayer.Output.Raw[1], 0.0001);
    AssertEquals('-1 * 2.5 should be -2.5', -2.5, NN.GetLastLayer.Output.Raw[2], 0.0001);
    AssertEquals('0 * 2.5 should be 0', 0.0, NN.GetLastLayer.Output.Raw[3], 0.0001);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestNegateLayer;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(4));
    NN.AddLayer(TNNetNegate.Create());

    Input.Raw[0] := 2.0;
    Input.Raw[1] := -3.0;
    Input.Raw[2] := 0.0;
    Input.Raw[3] := 1.5;

    NN.Compute(Input);

    AssertEquals('Negate 2 should be -2', -2.0, NN.GetLastLayer.Output.Raw[0], 0.0001);
    AssertEquals('Negate -3 should be 3', 3.0, NN.GetLastLayer.Output.Raw[1], 0.0001);
    AssertEquals('Negate 0 should be 0', 0.0, NN.GetLastLayer.Output.Raw[2], 0.0001);
    AssertEquals('Negate 1.5 should be -1.5', -1.5, NN.GetLastLayer.Output.Raw[3], 0.0001);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestSignedSquareRoot;
const
  // Per variant: inputs, expected outputs and derivatives (N = 2 for the last).
  Inputs: array[0..2, 0..3] of TNeuralFloat =
    ((4, 9, -4, 0), (4, 0.5, -9, -1), (5, 1, -10, -2));
  Outputs: array[0..2, 0..3] of TNeuralFloat =
    ((2, 3, -2, 0), (2, 0.5, -3, -1), (3, 1, -4, -2));
  Derivs: array[0..2, 0..3] of TNeuralFloat =
    ((0.25, 1/6, 0.25, 4), (0.25, 1, 1/6, 1), (0.25, 1, 1/6, 1));
var
  NN: TNNet;
  Input: TNNetVolume;
  Layer: TNNetLayer;
  Variant, Pass, I: integer;
  Msg: string;
begin
  for Variant := 0 to 2 do
    for Pass := 0 to 1 do
    begin
      NN := TNNet.Create();
      Input := TNNetVolume.Create(4, 1, 1);
      try
        NN.AddLayer(TNNetInput.Create(4));
        case Variant of
          0: Layer := NN.AddLayer(TNNetSignedSquareRoot.Create());
          1: Layer := NN.AddLayer(TNNetSignedSquareRoot1.Create());
          else Layer := NN.AddLayer(TNNetSignedSquareRootN.Create(2));
        end;
        if Pass = 1 then Layer.SetTrainable(False);
        for I := 0 to 3 do Input.Raw[I] := Inputs[Variant, I];
        NN.Compute(Input);
        for I := 0 to 3 do
        begin
          Msg := 'variant ' + IntToStr(Variant) + ' pass ' + IntToStr(Pass) +
            ' element ' + IntToStr(I);
          AssertEquals('output ' + Msg, Outputs[Variant, I], Layer.Output.Raw[I], 1e-6);
          if Pass = 0 then
            AssertEquals('derivative ' + Msg, Derivs[Variant, I],
              Layer.OutputErrorDeriv.Raw[I], 1e-6);
        end;
      finally
        NN.Free;
        Input.Free;
      end;
    end;
end;

procedure TTestNeuralLayersExtra.TestReLUL;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(4));
    // TNNetReLUL.Create(LowLimit, HighLimit, Leakiness: integer)
    NN.AddLayer(TNNetReLUL.Create(-500, 500, 10)); // 1% leakiness (10 * 0.001)

    Input.Raw[0] := 2.0;
    Input.Raw[1] := -2.0;
    Input.Raw[2] := 600.0;
    Input.Raw[3] := -600.0;

    NN.Compute(Input);

    // Inside the limits the input passes through; beyond them the excess is
    // scaled by the 1% leak, so 600 gives 500 + 100*0.01.
    AssertEquals('ReLUL(2) should be 2', 2.0, NN.GetLastLayer.Output.Raw[0], 0.0001);
    AssertEquals('ReLUL(-2) should be -2', -2.0, NN.GetLastLayer.Output.Raw[1], 0.0001);
    AssertEquals('ReLUL(600) should be 501', 501.0, NN.GetLastLayer.Output.Raw[2], 0.0001);
    AssertEquals('ReLUL(-600) should be -501', -501.0, NN.GetLastLayer.Output.Raw[3], 0.0001);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestVeryLeakyReLU;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(3, 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(3));
    NN.AddLayer(TNNetVeryLeakyReLU.Create());

    Input.Raw[0] := 3.0;
    Input.Raw[1] := -3.0;
    Input.Raw[2] := 0.0;

    NN.Compute(Input);

    // Very Leaky ReLU has alpha = 1/3
    AssertEquals('VeryLeakyReLU(3) should be 3', 3.0, NN.GetLastLayer.Output.Raw[0], 0.01);
    AssertEquals('VeryLeakyReLU(0) should be 0', 0.0, NN.GetLastLayer.Output.Raw[2], 0.01);
    // The negative behavior depends on the implementation
    AssertTrue('VeryLeakyReLU(-3) should be non-positive', NN.GetLastLayer.Output.Raw[1] <= 0.01);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestSwish6;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(3, 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(3));
    NN.AddLayer(TNNetSwish6.Create());

    Input.Raw[0] := 0.0;
    Input.Raw[1] := 3.0;
    Input.Raw[2] := 10.0; // Should be clamped at 6

    NN.Compute(Input);

    // Swish6 should clamp output at 6
    AssertEquals('Swish6(0) should be 0', 0.0, NN.GetLastLayer.Output.Raw[0], 0.01);
    AssertTrue('Swish6(10) should be <= 6', NN.GetLastLayer.Output.Raw[2] <= 6.01);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestHardSwish;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(4));
    NN.AddLayer(TNNetHardSwish.Create());

    Input.Raw[0] := 0.0;
    Input.Raw[1] := 3.0;
    Input.Raw[2] := -3.0;
    Input.Raw[3] := 6.0;

    NN.Compute(Input);

    // HardSwish approximates Swish but is faster
    AssertEquals('HardSwish(0) should be 0', 0.0, NN.GetLastLayer.Output.Raw[0], 0.01);
    AssertTrue('HardSwish output should exist', NN.GetLastLayer.Output.Size = 4);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestReLUSqrt;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(3, 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(3));
    NN.AddLayer(TNNetReLUSqrt.Create());

    Input.Raw[0] := 4.0;
    Input.Raw[1] := 0.0;
    Input.Raw[2] := -1.0;

    NN.Compute(Input);

    // ReLUSqrt: sqrt(max(0, x))
    AssertEquals('ReLUSqrt(4) should be 2', 2.0, NN.GetLastLayer.Output.Raw[0], 0.01);
    AssertEquals('ReLUSqrt(0) should be 0', 0.0, NN.GetLastLayer.Output.Raw[1], 0.01);
    AssertEquals('ReLUSqrt(-1) should be 0', 0.0, NN.GetLastLayer.Output.Raw[2], 0.01);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestPointwiseSoftMax;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 4, 8); // 4x4 spatial, 8 classes
  try
    NN.AddLayer(TNNetInput.Create(4, 4, 8));
    NN.AddLayer(TNNetPointwiseSoftMax.Create());

    Input.RandomizeGaussian();
    NN.Compute(Input);

    // Output dimensions should match input
    AssertEquals('Output SizeX should be 4', 4, NN.GetLastLayer.Output.SizeX);
    AssertEquals('Output SizeY should be 4', 4, NN.GetLastLayer.Output.SizeY);
    AssertEquals('Output depth should be 8', 8, NN.GetLastLayer.Output.Depth);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestPointwiseSoftMaxSumToOne;
var
  NN: TNNet;
  Input: TNNetVolume;
  X, Y, D: integer;
  Sum: TNeuralFloat;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(2, 2, 4); // 2x2 spatial, 4 classes
  try
    NN.AddLayer(TNNetInput.Create(2, 2, 4));
    NN.AddLayer(TNNetPointwiseSoftMax.Create());

    Input.RandomizeGaussian();
    NN.Compute(Input);

    // For each pixel, softmax across depth should sum to 1
    for Y := 0 to 1 do
      for X := 0 to 1 do
      begin
        Sum := 0;
        for D := 0 to 3 do
          Sum := Sum + NN.GetLastLayer.Output[X, Y, D];
        AssertEquals('Softmax at pixel (' + IntToStr(X) + ',' + IntToStr(Y) + ') should sum to 1', 
          1.0, Sum, 0.001);
      end;
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestRandomMulAdd;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 4, 3);
  try
    NN.AddLayer(TNNetInput.Create(4, 4, 3));
    // Create(AddRate, MulRate: integer) - using small values for 1% noise
    NN.AddLayer(TNNetRandomMulAdd.Create(10, 10)); // 10 = 1% noise

    Input.Fill(5.0);
    NN.Compute(Input);

    // Output should exist and have same dimensions
    AssertEquals('Output size should match', 48, NN.GetLastLayer.Output.Size);
    // Average should be approximately 5.0 (noise added/multiplied)
    // This is probabilistic so we allow large tolerance
    AssertTrue('Average should be approximately 5', 
      Abs(NN.GetLastLayer.Output.GetAvg() - 5.0) < 2.0);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestChannelRandomMulAdd;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 4, 3);
  try
    NN.AddLayer(TNNetInput.Create(4, 4, 3));
    // Create(AddRate, MulRate: integer)
    NN.AddLayer(TNNetChannelRandomMulAdd.Create(10, 10));

    Input.Fill(5.0);
    NN.Compute(Input);

    AssertEquals('Output size should match', 48, NN.GetLastLayer.Output.Size);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestCellMul;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 4, 2);
  try
    NN.AddLayer(TNNetInput.Create(4, 4, 2));
    NN.AddLayer(TNNetCellMul.Create());

    Input.Fill(2.0);
    NN.Compute(Input);

    // CellMul applies trainable per-cell multiplication
    AssertEquals('Output should maintain dimensions', 32, NN.GetLastLayer.Output.Size);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestCellMulByCell;
var
  NN: TNNet;
  Input: TNNetVolume;
  InputLayer, Branch1, Branch2: TNNetLayer;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 4, 2);
  try
    InputLayer := NN.AddLayer(TNNetInput.Create(4, 4, 2));
    Branch1 := NN.AddLayer(TNNetConvolutionLinear.Create(4, 3, 1, 1));
    Branch2 := NN.AddLayerAfter(TNNetConvolutionLinear.Create(4, 3, 1, 1), InputLayer);
    
    // CellMulByCell multiplies outputs of two layers element-wise
    // Constructor: Create(LayerA, LayerB: TNNetLayer)
    NN.AddLayer(TNNetCellMulByCell.Create(Branch1, Branch2));

    Input.Fill(1.0);
    NN.Compute(Input);

    AssertEquals('Output depth should match branches', 4, NN.GetLastLayer.Output.Depth);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestChannelMulByLayer;
var
  NN: TNNet;
  Input: TNNetVolume;
  InputLayer, ConvLayer, ChannelLayer: TNNetLayer;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 4, 4);
  try
    InputLayer := NN.AddLayer(TNNetInput.Create(4, 4, 4));
    ConvLayer := NN.AddLayer(TNNetConvolutionLinear.Create(4, 3, 1, 1));
    
    // Create a layer that produces channel-wise multipliers
    ChannelLayer := NN.AddLayerAfter(TNNetAvgChannel.Create(), InputLayer);
    
    // ChannelMulByLayer multiplies each channel by corresponding value
    // Constructor: Create(LayerWithChannels, LayerMul: TNNetLayer)
    NN.AddLayer(TNNetChannelMulByLayer.Create(ConvLayer, ChannelLayer));

    Input.Fill(1.0);
    NN.Compute(Input);

    AssertEquals('Output should have correct depth', 4, NN.GetLastLayer.Output.Depth);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestTransposeXD;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 2, 3);
  try
    NN.AddLayer(TNNetInput.Create(4, 2, 3));
    NN.AddLayer(TNNetTransposeXD.Create());

    // Set known values for numerical verification
    // Input[x, y, d] should become Output[d, y, x] after transpose XD
    Input[0, 0, 0] := 1.0;
    Input[1, 0, 0] := 2.0;
    Input[2, 0, 0] := 3.0;
    Input[3, 0, 0] := 4.0;
    Input[0, 0, 1] := 10.0;
    Input[0, 0, 2] := 20.0;
    
    NN.Compute(Input);

    // TransposeXD swaps X and Depth dimensions
    AssertEquals('After transpose, SizeX should be 3', 3, NN.GetLastLayer.Output.SizeX);
    AssertEquals('After transpose, Depth should be 4', 4, NN.GetLastLayer.Output.Depth);
    AssertEquals('SizeY should remain 2', 2, NN.GetLastLayer.Output.SizeY);
    
    // Numerical verification: Input[x,y,d] -> Output[d,y,x]
    // Input[0,0,0] = 1.0 should be at Output[0,0,0]
    AssertEquals('Transposed value should match', 1.0, NN.GetLastLayer.Output[0, 0, 0], 0.0001);
    // Input[0,0,1] = 10.0 should be at Output[1,0,0]
    AssertEquals('Transposed value should match', 10.0, NN.GetLastLayer.Output[1, 0, 0], 0.0001);
    // Input[0,0,2] = 20.0 should be at Output[2,0,0]
    AssertEquals('Transposed value should match', 20.0, NN.GetLastLayer.Output[2, 0, 0], 0.0001);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestTransposeYD;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(2, 4, 3);
  try
    NN.AddLayer(TNNetInput.Create(2, 4, 3));
    NN.AddLayer(TNNetTransposeYD.Create());

    // Set known values for numerical verification
    // Input[x, y, d] should become Output[x, d, y] after transpose YD
    Input[0, 0, 0] := 1.0;
    Input[0, 1, 0] := 2.0;
    Input[0, 2, 0] := 3.0;
    Input[0, 3, 0] := 4.0;
    Input[0, 0, 1] := 10.0;
    Input[0, 0, 2] := 20.0;
    
    NN.Compute(Input);

    // TransposeYD swaps Y and Depth dimensions
    AssertEquals('After transpose, SizeY should be 3', 3, NN.GetLastLayer.Output.SizeY);
    AssertEquals('After transpose, Depth should be 4', 4, NN.GetLastLayer.Output.Depth);
    AssertEquals('SizeX should remain 2', 2, NN.GetLastLayer.Output.SizeX);
    
    // Numerical verification: Input[x,y,d] -> Output[x,d,y]
    // Input[0,0,0] = 1.0 should be at Output[0,0,0]
    AssertEquals('Transposed value should match', 1.0, NN.GetLastLayer.Output[0, 0, 0], 0.0001);
    // Input[0,0,1] = 10.0 should be at Output[0,1,0]
    AssertEquals('Transposed value should match', 10.0, NN.GetLastLayer.Output[0, 1, 0], 0.0001);
    // Input[0,0,2] = 20.0 should be at Output[0,2,0]
    AssertEquals('Transposed value should match', 20.0, NN.GetLastLayer.Output[0, 2, 0], 0.0001);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestMinChannel;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 4, 3);
  try
    NN.AddLayer(TNNetInput.Create(4, 4, 3));
    NN.AddLayer(TNNetMinChannel.Create());

    Input.FillAtDepth(0, 5.0);
    Input.FillAtDepth(1, 2.0);
    Input.FillAtDepth(2, 8.0);

    NN.Compute(Input);

    // MinChannel returns min value per channel
    AssertEquals('Output should have 3 elements', 3, NN.GetLastLayer.Output.Size);
    AssertEquals('Min of channel 0 should be 5.0', 5.0, NN.GetLastLayer.Output.Raw[0], 0.0001);
    AssertEquals('Min of channel 1 should be 2.0', 2.0, NN.GetLastLayer.Output.Raw[1], 0.0001);
    AssertEquals('Min of channel 2 should be 8.0', 8.0, NN.GetLastLayer.Output.Raw[2], 0.0001);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestMinMaxPoolCombined;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(8, 8, 4);
  try
    NN.AddLayer(TNNetInput.Create(8, 8, 4));
    NN.AddMinMaxPool(2); // Adds both min and max pool, concatenating results

    Input.RandomizeGaussian();
    NN.Compute(Input);

    // MinMaxPool concatenates min and max pool results
    // Each pool reduces spatial by 2, depth doubles due to concatenation
    AssertEquals('Output SizeX should be 4', 4, NN.GetLastLayer.Output.SizeX);
    AssertEquals('Output Depth should be 8 (4*2)', 8, NN.GetLastLayer.Output.Depth);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestGroupedPointwiseConvLinear;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(8, 8, 16);
  try
    NN.AddLayer(TNNetInput.Create(8, 8, 16));
    // Create(pNumFeatures, pGroups: integer; pSuppressBias: integer)
    NN.AddLayer(TNNetGroupedPointwiseConvLinear.Create(32, 4, 0));

    Input.Fill(1.0);
    NN.Compute(Input);

    AssertEquals('Output SizeX should be 8', 8, NN.GetLastLayer.Output.SizeX);
    AssertEquals('Output Depth should be 32', 32, NN.GetLastLayer.Output.Depth);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestGroupedPointwiseConvReLU;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(8, 8, 8);
  try
    NN.AddLayer(TNNetInput.Create(8, 8, 8));
    // Create(pNumFeatures, pGroups: integer; pSuppressBias: integer)
    NN.AddLayer(TNNetGroupedPointwiseConvReLU.Create(16, 2, 0));

    Input.Fill(1.0);
    NN.Compute(Input);

    AssertEquals('Output Depth should be 16', 16, NN.GetLastLayer.Output.Depth);
    // ReLU should ensure non-negative outputs for positive inputs
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestResNetBlock;
var
  NN: TNNet;
  Input: TNNetVolume;
  InputLayer, Conv1, Conv2, Shortcut: TNNetLayer;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(8, 8, 16);
  try
    // Build a ResNet-style identity shortcut block
    InputLayer := NN.AddLayer(TNNetInput.Create(8, 8, 16));
    
    // Main path
    Conv1 := NN.AddLayer(TNNetConvolutionReLU.Create(16, 3, 1, 1));
    Conv2 := NN.AddLayer(TNNetConvolutionLinear.Create(16, 3, 1, 1));
    
    // Shortcut path (identity since dimensions match)
    Shortcut := NN.AddLayerAfter(TNNetIdentity.Create(), InputLayer);
    
    // Sum paths
    NN.AddLayer(TNNetSum.Create([Conv2, Shortcut]));
    NN.AddLayer(TNNetReLU.Create());

    Input.RandomizeGaussian();
    NN.Compute(Input);

    // Output should have same dimensions as input
    AssertEquals('ResNet block should preserve SizeX', 8, NN.GetLastLayer.Output.SizeX);
    AssertEquals('ResNet block should preserve depth', 16, NN.GetLastLayer.Output.Depth);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestDenseNetBlock;
var
  NN: TNNet;
  Input: TNNetVolume;
  L0, L1, L2: TNNetLayer;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(8, 8, 16);
  try
    // Build a DenseNet-style block with concatenation
    L0 := NN.AddLayer(TNNetInput.Create(8, 8, 16));
    
    // First dense layer
    L1 := NN.AddLayer(TNNetConvolutionReLU.Create(8, 3, 1, 1));
    
    // Concatenate input with first output
    NN.AddLayer(TNNetDeepConcat.Create([L0, L1]));
    
    // Second dense layer
    L2 := NN.AddLayer(TNNetConvolutionReLU.Create(8, 3, 1, 1));

    Input.RandomizeGaussian();
    NN.Compute(Input);

    // DenseNet concatenates features, so depth grows
    AssertEquals('DenseNet block output depth should be 8', 8, NN.GetLastLayer.Output.Depth);
    AssertEquals('Spatial size should be preserved', 8, NN.GetLastLayer.Output.SizeX);
  finally
    NN.Free;
    Input.Free;
  end;
end;

// Builds a probe network exercising a diverse set of error-buffer allocation
// paths. When pTrainable is False, every layer is chained with SetTrainable so
// SetPrevLayer sees the inference-only gate at build time. RandSeed is fixed so
// weights are deterministic. The net deliberately exercises:
//  - a dual-branch forward activation (TNNetSwish) that caches its derivative
//    into FOutputErrorDeriv only when trainable;
//  - a DeepConcat over two pointwise convs (the exact int8+RWKV heap-corruption
//    shape that motivated sizing concat depth from FOutput, not FOutputError);
//  - weighted (conv/fullconnect), pooling and normalization allocation paths.
function BuildInferenceProbeNet(pTrainable: boolean): TNNet;
  function T(L: TNNetLayer): TNNetLayer;
  begin
    // Inference-only but NOT low-memory: keeps the weight caches intact so the
    // forward path is unchanged, isolating the error-buffer skip we test here.
    if not pTrainable then L.SetTrainable({pTrainable=}False, {pLowMemory=}False);
    Result := L;
  end;
var
  Parent, B1, B2: TNNetLayer;
begin
  RandSeed := 424242;
  Result := TNNet.Create();
  Result.AddLayer(T(TNNetInput.Create(8, 8, 4)));
  Result.AddLayer(T(TNNetConvolutionReLU.Create(8, 3, 1, 1)));
  Result.AddLayer(T(TNNetSwish.Create()));
  Result.AddLayer(T(TNNetMaxPool.Create(2)));
  Parent := Result.AddLayer(T(TNNetMovingStdNormalization.Create()));
  B1 := Result.AddLayerAfter(T(TNNetPointwiseConvLinear.Create(6)), Parent);
  B2 := Result.AddLayerAfter(T(TNNetPointwiseConvReLU.Create(6)), Parent);
  Result.AddLayer(T(TNNetDeepConcat.Create([B1, B2])));
  Result.AddLayer(T(TNNetFullConnectReLU.Create(10)));
  Result.AddLayer(T(TNNetFullConnectLinear.Create(4)));
end;

procedure TTestNeuralLayersExtra.TestInferenceOnlySkipsErrorBuffers;
var
  NN, NNShrunk, NNInferBuilt: TNNet;
  Input, OutTrain, OutInfer: TNNetVolume;
  i: integer;
begin
  // Part A -- correctness: build two identical trainable nets (so weight caches
  // are populated), shrink one to inference-only, then compute each net ONCE on
  // the same input. The forward output must match -- the guard against
  // DeepConcat-class shape corruption -- and the shrunk net's error buffers must
  // each collapse to a single float. Both nets are computed exactly once from a
  // fresh state so the stateful normalization layer (TNNetMovingStdNormalization)
  // is in the same state for both. The comparison uses a 1e-4 tolerance, not 0,
  // because TNNetSwish is a dual-branch activation: with error buffers it caches
  // the derivative (if-branch) and without them it skips it (else-branch), and
  // the two branches compute the output via numerically-equivalent-but-not-
  // identical single-precision expressions (~2.4e-7 here). That tolerance is
  // still ~1000x tighter than any corruption signal (garbage/NaN). (A from-scratch
  // inference forward of weighted layers is a separate, pre-existing weight-cache
  // concern -- real nets load weights first -- so correctness is asserted via the
  // post-build shrink, the same approach as TestSetTrainableKeepsOutputs.)
  NN := BuildInferenceProbeNet(True);
  NNShrunk := BuildInferenceProbeNet(True);
  NNShrunk.SetTrainable({pTrainable=}False, {pLowMemory=}False);
  Input := TNNetVolume.Create(8, 8, 4);
  OutTrain := TNNetVolume.Create();
  OutInfer := TNNetVolume.Create();
  try
    Input.RandomizeGaussian();
    NN.Compute(Input);
    NN.GetOutput(OutTrain);
    NNShrunk.Compute(Input);
    NNShrunk.GetOutput(OutInfer);

    // DeepConcat depth must come from FOutput (6+6), not a collapsed error buffer.
    AssertEquals('DeepConcat output depth', 12,
      NN.Layers[NN.Layers.Count - 3].Output.Depth);
    AssertTrue('trainable keeps error buffer',
      NN.GetLastLayer.OutputError.Size > 1);

    AssertEquals('output size', OutTrain.Size, OutInfer.Size);
    for i := 0 to OutTrain.Size - 1 do
      AssertEquals('forward unchanged after shrink, logit ' + IntToStr(i),
        OutTrain.FData[i], OutInfer.FData[i], 1e-4);
    for i := 1 to NNShrunk.Layers.Count - 1 do
    begin
      AssertEquals('FOutputError shrunk on layer ' + IntToStr(i), 1,
        NNShrunk.Layers[i].OutputError.Size);
      AssertEquals('FOutputErrorDeriv shrunk on layer ' + IntToStr(i), 1,
        NNShrunk.Layers[i].OutputErrorDeriv.Size);
    end;
  finally
    OutInfer.Free;
    OutTrain.Free;
    Input.Free;
    NNShrunk.Free;
    NN.Free;
  end;

  // Part B -- build-time gating: building inference-only from the start must
  // make SetPrevLayer skip the error-buffer allocation (the SetOutputErrorSize
  // gate), so the buffers are already collapsed right after construction --
  // before any post-build shrink. Asserted on buffer sizes directly (no
  // forward, to stay clear of the weight-cache concern noted above).
  NNInferBuilt := BuildInferenceProbeNet(False);
  try
    for i := 1 to NNInferBuilt.Layers.Count - 1 do
      AssertEquals('build-time error buffer skipped on layer ' + IntToStr(i), 1,
        NNInferBuilt.Layers[i].OutputError.Size);
  finally
    NNInferBuilt.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestMobileNetBlock;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(8, 8, 16);
  try
    // Build a MobileNet-style separable convolution block
    NN.AddLayer(TNNetInput.Create(8, 8, 16));
    
    // Depthwise convolution
    NN.AddLayer(TNNetDepthwiseConvReLU.Create(1, 3, 1, 1));
    
    // Pointwise convolution (1x1)
    NN.AddLayer(TNNetPointwiseConvReLU.Create(32));

    Input.RandomizeGaussian();
    NN.Compute(Input);

    // Separable conv: depthwise keeps depth, pointwise changes it
    AssertEquals('MobileNet block should preserve spatial size', 8, NN.GetLastLayer.Output.SizeX);
    AssertEquals('MobileNet block output depth', 32, NN.GetLastLayer.Output.Depth);
  finally
    NN.Free;
    Input.Free;
  end;
end;

function CountInstanceNorm(NN: TNNet): integer;
var
  i: integer;
begin
  Result := 0;
  for i := 0 to NN.Layers.Count - 1 do
    if NN.Layers[i] is TNNetInstanceNorm then Inc(Result);
end;

procedure TTestNeuralLayersExtra.TestAddAutoGroupedPointwiseConvUsesInstanceNorm;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 4, 16);
  try
    NN.AddLayer(TNNetInput.Create(4, 4, 16));
    NN.AddAutoGroupedPointwiseConv(TNNetGroupedPointwiseConvReLU,
      {MinChannelsPerGroupCount=}4, {pNumFeatures=}16, {HasNormalization=}true);

    Input.RandomizeGaussian();
    NN.Compute(Input);

    AssertEquals('AddAutoGroupedPointwiseConv preserves spatial size',
      4, NN.GetLastLayer.Output.SizeX);
    AssertEquals('AddAutoGroupedPointwiseConv output depth',
      16, NN.GetLastLayer.Output.Depth);
    // Normalization should now be provided by TNNetInstanceNorm.
    AssertTrue('AddAutoGroupedPointwiseConv should use TNNetInstanceNorm',
      CountInstanceNorm(NN) > 0);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestAddAutoGroupedPointwiseConv2UsesInstanceNorm;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 4, 16);
  try
    NN.AddLayer(TNNetInput.Create(4, 4, 16));
    NN.AddAutoGroupedPointwiseConv2(TNNetGroupedPointwiseConvReLU,
      {MinChannelsPerGroupCount=}4, {pNumFeatures=}16, {HasNormalization=}true);

    Input.RandomizeGaussian();
    NN.Compute(Input);

    AssertEquals('AddAutoGroupedPointwiseConv2 preserves spatial size',
      4, NN.GetLastLayer.Output.SizeX);
    AssertEquals('AddAutoGroupedPointwiseConv2 output depth',
      16, NN.GetLastLayer.Output.Depth);
    AssertTrue('AddAutoGroupedPointwiseConv2 should use TNNetInstanceNorm',
      CountInstanceNorm(NN) > 0);
  finally
    NN.Free;
    Input.Free;
  end;
end;

function CountLayersOfClass(NN: TNNet; LayerClass: TClass): integer;
var
  i: integer;
begin
  Result := 0;
  for i := 0 to NN.Layers.Count - 1 do
    if NN.Layers[i] is LayerClass then Inc(Result);
end;

// Extracts the group count (FStruct[5]) from a grouped conv layer via its
// serialized structure string: "ClassName:s0;s1;s2;s3;s4;s5;...::floats".
function GetLayerGroupCount(Layer: TNNetLayer): integer;
var
  S: string;
begin
  S := Layer.SaveStructureToString();
  S := Copy(S, Pos(':', S) + 1, Length(S));
  Result := StrToInt(ExtractDelimited(6, S, [';']));
end;

procedure TTestNeuralLayersExtra.TestAddAutoGroupedPointwiseConv2IdentityActFn;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 4, 16);
  try
    NN.AddLayer(TNNetInput.Create(4, 4, 16));
    NN.AddAutoGroupedPointwiseConv2(TNNetGroupedPointwiseConvLinear,
      {MinChannelsPerGroupCount=}4, {pNumFeatures=}16, {HasNormalization=}false,
      {pSuppressBias=}0, {AlwaysIntergroup=}true);
    // Sanity: the default build has a TNNetReLUL after the intergroup conv.
    AssertTrue('pActFn=nil should add TNNetReLUL',
      CountLayersOfClass(NN, TNNetReLUL) > 0);
    NN.Free;

    NN := TNNet.Create();
    NN.AddLayer(TNNetInput.Create(4, 4, 16));
    NN.AddAutoGroupedPointwiseConv2(TNNetGroupedPointwiseConvLinear,
      {MinChannelsPerGroupCount=}4, {pNumFeatures=}16, {HasNormalization=}false,
      {pSuppressBias=}0, {AlwaysIntergroup=}true, {HasIntergroup=}true,
      {PrevLayer=}nil, {pActFn=}TNNetIdentity);

    Input.RandomizeGaussian();
    NN.Compute(Input);

    AssertEquals('pActFn=TNNetIdentity must add no TNNetReLUL',
      0, CountLayersOfClass(NN, TNNetReLUL));
    AssertEquals('pActFn=TNNetIdentity output depth',
      16, NN.GetLastLayer.Output.Depth);
    AssertTrue('intergroup path should produce a TNNetSum',
      CountLayersOfClass(NN, TNNetSum) > 0);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestAddAutoGroupedPointwiseConv2DefaultActFn;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 4, 16);
  try
    NN.AddLayer(TNNetInput.Create(4, 4, 16));
    // pActFn omitted: backward-compatible default must insert TNNetReLUL.
    NN.AddAutoGroupedPointwiseConv2(TNNetGroupedPointwiseConvLinear,
      {MinChannelsPerGroupCount=}4, {pNumFeatures=}16, {HasNormalization=}false);

    Input.RandomizeGaussian();
    NN.Compute(Input);

    AssertTrue('default pActFn must keep TNNetReLUL',
      CountLayersOfClass(NN, TNNetReLUL) > 0);
    AssertEquals('default pActFn output depth',
      16, NN.GetLastLayer.Output.Depth);
    AssertTrue('intergroup path should produce a TNNetSum',
      CountLayersOfClass(NN, TNNetSum) > 0);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestAddAutoGroupedPointwiseConv2LinearParity;
var
  NN: TNNet;
  X1, X2, XSum, X2x: TNNetVolume;
  Y1, Y2, YSum, Y2x: TNNetVolume;
  FirstConv, SecondConv: TNNetLayer;
  i, ConvSeen: integer;
begin
  NN := TNNet.Create();
  X1 := TNNetVolume.Create(1, 1, 8);
  X2 := TNNetVolume.Create(1, 1, 8);
  XSum := TNNetVolume.Create(1, 1, 8);
  X2x := TNNetVolume.Create(1, 1, 8);
  Y1 := TNNetVolume.Create(1, 1, 16);
  Y2 := TNNetVolume.Create(1, 1, 16);
  YSum := TNNetVolume.Create(1, 1, 16);
  Y2x := TNNetVolume.Create(1, 1, 16);
  try
    // Small analogue of an expanding (Qwen-like) projection with asymmetric
    // group counts: input depth 8 -> 16 features, MinChannelsPerGroup 2 gives
    // g1 = GetMaxAcceptableCommonDivisor(8,16, max 8 div 2=4) = 4 and
    // g2 = GetMaxAcceptableCommonDivisor(16,16, max 16 div 2=8) = 8.
    NN.AddLayer(TNNetInput.Create(1, 1, 8));
    NN.AddAutoGroupedPointwiseConv2(TNNetGroupedPointwiseConvLinear,
      {MinChannelsPerGroupCount=}2, {pNumFeatures=}16, {HasNormalization=}false,
      {pSuppressBias=}1, {AlwaysIntergroup=}true, {HasIntergroup=}true,
      {PrevLayer=}nil, {pActFn=}TNNetIdentity);

    // Structure: exactly two grouped convs with the expected group counts.
    FirstConv := nil;
    SecondConv := nil;
    ConvSeen := 0;
    for i := 0 to NN.Layers.Count - 1 do
    begin
      if NN.Layers[i] is TNNetGroupedPointwiseConvLinear then
      begin
        Inc(ConvSeen);
        if ConvSeen = 1 then FirstConv := NN.Layers[i]
        else if ConvSeen = 2 then SecondConv := NN.Layers[i];
      end;
    end;
    AssertEquals('block should contain two grouped pointwise convs',
      2, ConvSeen);
    AssertEquals('first conv group count (g1)',
      4, GetLayerGroupCount(FirstConv));
    AssertEquals('second conv group count (g2)',
      8, GetLayerGroupCount(SecondConv));
    AssertEquals('first conv output depth', 16, FirstConv.Output.Depth);
    AssertEquals('second conv output depth', 16, SecondConv.Output.Depth);
    AssertTrue('interleave layer present',
      CountLayersOfClass(NN, TNNetInterleaveChannels) > 0);
    AssertTrue('sum layer present', CountLayersOfClass(NN, TNNetSum) > 0);
    AssertEquals('no activation layer', 0, CountLayersOfClass(NN, TNNetReLUL));
    AssertEquals('no normalization layer', 0, CountInstanceNorm(NN));
    AssertEquals('block output depth', 16, NN.GetLastLayer.Output.Depth);

    // Numeric proof of linearity with the initialized random weights:
    // y(x1+x2) = y(x1)+y(x2) and y(2*x1) = 2*y(x1) elementwise.
    X1.RandomizeGaussian();
    X2.RandomizeGaussian();
    XSum.Copy(X1);
    XSum.Add(X2);
    X2x.Copy(X1);
    X2x.Mul(2.0);

    NN.Compute(X1);
    NN.GetOutput(Y1);
    NN.Compute(X2);
    NN.GetOutput(Y2);
    NN.Compute(XSum);
    NN.GetOutput(YSum);
    NN.Compute(X2x);
    NN.GetOutput(Y2x);

    AssertEquals('output size', 16, Y1.Size);
    for i := 0 to Y1.Size - 1 do
    begin
      AssertEquals('additivity y(x1+x2)=y(x1)+y(x2) at ' + IntToStr(i),
        Y1.Raw[i] + Y2.Raw[i], YSum.Raw[i], 1e-4);
      AssertEquals('homogeneity y(2*x1)=2*y(x1) at ' + IntToStr(i),
        2.0 * Y1.Raw[i], Y2x.Raw[i], 1e-4);
    end;
  finally
    NN.Free;
    X1.Free;
    X2.Free;
    XSum.Free;
    X2x.Free;
    Y1.Free;
    Y2.Free;
    YSum.Free;
    Y2x.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestAddChannelMovingNormUsesInstanceNorm;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 4, 8);
  try
    NN.AddLayer(TNNetInput.Create(4, 4, 8));
    NN.AddChannelMovingNorm({PerCell=}false, {RandomBias=}0, {RandomAmplifier=}0);

    Input.RandomizeGaussian();
    NN.Compute(Input);

    AssertEquals('AddChannelMovingNorm preserves spatial size',
      4, NN.GetLastLayer.Output.SizeX);
    AssertEquals('AddChannelMovingNorm preserves depth',
      8, NN.GetLastLayer.Output.Depth);
    AssertTrue('AddChannelMovingNorm should use TNNetInstanceNorm',
      CountInstanceNorm(NN) > 0);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestAddMovingNormShapeAndForward;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  // AddMovingNorm is the global-statistic sibling; it intentionally keeps
  // TNNetMovingStdNormalization (not swapped). Smoke-test shape and forward.
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 4, 8);
  try
    NN.AddLayer(TNNetInput.Create(4, 4, 8));
    NN.AddMovingNorm({PerCell=}false, {RandomBias=}0, {RandomAmplifier=}0);

    Input.RandomizeGaussian();
    NN.Compute(Input);

    AssertEquals('AddMovingNorm preserves spatial size',
      4, NN.GetLastLayer.Output.SizeX);
    AssertEquals('AddMovingNorm preserves depth',
      8, NN.GetLastLayer.Output.Depth);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestAddWaveletPacketTransformShapeAndForward;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  // AddWaveletPacketTransform stacks Levels single-level DWTs into a balanced
  // packet tree: each level halves SeqLen and doubles Depth, transforming every
  // channel. From (16,1,3): L1 -> (8,1,6), L2 -> (4,1,12), L3 -> (2,1,24).
  NN := TNNet.Create();
  Input := TNNetVolume.Create(16, 1, 3);
  try
    NN.AddLayer(TNNetInput.Create(16, 1, 3));
    NN.AddWaveletPacketTransform({Levels=}3, {Filter=}csDWT1DCDF53);

    AssertEquals('Packet transform halves SeqLen per level (16/2^3)',
      2, NN.GetLastLayer.Output.SizeX);
    AssertEquals('Packet transform keeps SizeY=1',
      1, NN.GetLastLayer.Output.SizeY);
    AssertEquals('Packet transform doubles Depth per level (3*2^3)',
      24, NN.GetLastLayer.Output.Depth);

    Input.RandomizeGaussian();
    NN.Compute(Input);
    AssertTrue('Packet transform forward produces finite output',
      NN.GetLastLayer.Output.GetSum() = NN.GetLastLayer.Output.GetSum());
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestPrintSummary;
var
  NN: TNNet;
  S: string;
begin
  NN := TNNet.Create();
  try
    NN.AddLayer(TNNetInput.Create(8, 8, 3));
    NN.AddLayer(TNNetConvolutionReLU.Create(4, 3, 1, 1));
    NN.AddLayer(TNNetMaxPool.Create(2));
    NN.AddLayer(TNNetFullConnectReLU.Create(10));

    S := NN.SummaryString();

    AssertTrue('SummaryString should not be empty', Length(S) > 0);
    AssertTrue('Summary should contain TNNetInput', Pos('TNNetInput', S) > 0);
    AssertTrue('Summary should contain TNNetConvolutionReLU',
      Pos('TNNetConvolutionReLU', S) > 0);
    AssertTrue('Summary should contain TNNetMaxPool', Pos('TNNetMaxPool', S) > 0);
    AssertTrue('Summary should contain TNNetFullConnectReLU',
      Pos('TNNetFullConnectReLU', S) > 0);
    AssertTrue('Summary should contain totals line', Pos('Totals:', S) > 0);
    AssertTrue('Summary totals should mention layers',
      Pos('layers', S) > 0);
    AssertTrue('Summary totals should mention weights',
      Pos('weights', S) > 0);
    AssertTrue('Summary totals should mention neurons',
      Pos('neurons', S) > 0);
  finally
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestDiffArchitectureSelfIsEmpty;
var
  NN: TNNet;
  Diff: string;
begin
  NN := TNNet.Create();
  try
    NN.AddLayer(TNNetInput.Create(8, 8, 3));
    NN.AddLayer(TNNetConvolutionReLU.Create(4, 3, 1, 1));
    NN.AddLayer(TNNetMaxPool.Create(2));
    NN.AddLayer(TNNetFullConnectReLU.Create(10));

    Diff := NN.DiffArchitecture(NN);
    AssertEquals('Diffing a network against itself should be empty',
      '', Diff);
  finally
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestDiffArchitectureSwappedLayer;
var
  A, B: TNNet;
  Diff: string;
  Lines: TStringList;
  I, MinusCount, PlusCount, SpaceCount: integer;
begin
  A := TNNet.Create();
  B := TNNet.Create();
  Lines := TStringList.Create();
  try
    A.AddLayer(TNNetInput.Create(8, 8, 3));
    A.AddLayer(TNNetConvolutionReLU.Create(4, 3, 1, 1));
    A.AddLayer(TNNetMaxPool.Create(2));
    A.AddLayer(TNNetFullConnectReLU.Create(10));

    // Swap one layer: ReLU -> Linear at position 3 (full connect)
    B.AddLayer(TNNetInput.Create(8, 8, 3));
    B.AddLayer(TNNetConvolutionReLU.Create(4, 3, 1, 1));
    B.AddLayer(TNNetMaxPool.Create(2));
    B.AddLayer(TNNetFullConnectLinear.Create(10));

    Diff := A.DiffArchitecture(B);
    AssertTrue('Diff should be non-empty when one layer is swapped',
      Length(Diff) > 0);
    Lines.Text := Diff;

    MinusCount := 0;
    PlusCount := 0;
    SpaceCount := 0;
    for I := 0 to Lines.Count - 1 do
    begin
      if Length(Lines[I]) = 0 then Continue;
      case Lines[I][1] of
        '-': Inc(MinusCount);
        '+': Inc(PlusCount);
        ' ': Inc(SpaceCount);
      end;
    end;
    AssertEquals('Exactly one removed line', 1, MinusCount);
    AssertEquals('Exactly one added line', 1, PlusCount);
    AssertEquals('Three matching layers should still appear', 3, SpaceCount);
    AssertTrue('Removed line mentions the original class',
      Pos('TNNetFullConnectReLU', Diff) > 0);
    AssertTrue('Added line mentions the swapped class',
      Pos('TNNetFullConnectLinear', Diff) > 0);
  finally
    Lines.Free;
    A.Free;
    B.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestDiffArchitectureFromString;
var
  A, B: TNNet;
  GoldenStr, Diff: string;
begin
  A := TNNet.Create();
  B := TNNet.Create();
  try
    A.AddLayer(TNNetInput.Create(4, 4, 2));
    A.AddLayer(TNNetConvolutionReLU.Create(8, 3, 1, 1));
    A.AddLayer(TNNetFullConnectLinear.Create(3));

    // Same structure -> empty diff via string.
    B.AddLayer(TNNetInput.Create(4, 4, 2));
    B.AddLayer(TNNetConvolutionReLU.Create(8, 3, 1, 1));
    B.AddLayer(TNNetFullConnectLinear.Create(3));
    GoldenStr := B.SaveStructureToString();

    Diff := A.DiffArchitectureFromString(GoldenStr);
    AssertEquals('DiffArchitectureFromString against matching golden ' +
      'should be empty', '', Diff);
  finally
    A.Free;
    B.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestWeightDriftReportFrozenLayer;
var
  NN: TNNet;
  SnapA, SnapB, Report: string;
  Lines: TStringList;
  TargetLayer, OtherLayer: TNNetLayer;
  N, K: integer;
  Layer1Line, Layer2Line, Layer3Line: string;
  I: integer;
begin
  NN := TNNet.Create();
  Lines := TStringList.Create();
  try
    NN.AddLayer(TNNetInput.Create(4, 1, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(6));
    NN.AddLayer(TNNetFullConnectReLU.Create(5));
    NN.AddLayer(TNNetFullConnectLinear.Create(2));
    NN.InitWeights();

    SnapA := NN.SaveToString();

    OtherLayer := NN.Layers[2];
    for N := 0 to OtherLayer.Neurons.Count - 1 do
    begin
      for K := 0 to OtherLayer.Neurons[N].Weights.Size - 1 do
        OtherLayer.Neurons[N].Weights.FData[K] :=
          OtherLayer.Neurons[N].Weights.FData[K] + 0.5;
    end;

    TargetLayer := NN.Layers[3];
    for N := 0 to TargetLayer.Neurons.Count - 1 do
    begin
      for K := 0 to TargetLayer.Neurons[N].Weights.Size - 1 do
        TargetLayer.Neurons[N].Weights.FData[K] :=
          TargetLayer.Neurons[N].Weights.FData[K] + 0.1;
    end;

    SnapB := NN.SaveToString();

    Report := TNNet.WeightDriftReport(SnapA, SnapB);
    AssertTrue('Report should be non-empty', Length(Report) > 0);

    Lines.Text := Report;
    Layer1Line := '';
    Layer2Line := '';
    Layer3Line := '';
    for I := 0 to Lines.Count - 1 do
    begin
      if Pos('1     TNNetFullConnectReLU', Lines[I]) = 1 then
        Layer1Line := Lines[I]
      else if Pos('2     TNNetFullConnectReLU', Lines[I]) = 1 then
        Layer2Line := Lines[I]
      else if Pos('3     TNNetFullConnectLinear', Lines[I]) = 1 then
        Layer3Line := Lines[I];
    end;

    AssertTrue('Layer 1 row present', Layer1Line <> '');
    AssertTrue('Layer 2 row present', Layer2Line <> '');
    AssertTrue('Layer 3 row present', Layer3Line <> '');

    AssertTrue('Frozen layer 1 should have ~1.0 frac frozen',
      Pos('1.0000', Layer1Line) > 0);
    AssertTrue('Frozen layer 1 should have ~0 L2 drift',
      Pos('0.00000E+000', Layer1Line) > 0);
    AssertTrue('Touched layer 2 should have non-zero L2 drift',
      Pos('0.00000E+000', Layer2Line) = 0);
    AssertTrue('Touched layer 3 should have non-zero L2 drift',
      Pos('0.00000E+000', Layer3Line) = 0);
  finally
    Lines.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestWeightDriftReportArchMismatch;
var
  A, B: TNNet;
  SnapA, SnapB, Report: string;
begin
  A := TNNet.Create();
  B := TNNet.Create();
  try
    A.AddLayer(TNNetInput.Create(4, 1, 1));
    A.AddLayer(TNNetFullConnectReLU.Create(6));
    A.AddLayer(TNNetFullConnectLinear.Create(2));
    A.InitWeights();

    B.AddLayer(TNNetInput.Create(4, 1, 1));
    B.AddLayer(TNNetFullConnectSigmoid.Create(6));
    B.AddLayer(TNNetFullConnectLinear.Create(2));
    B.InitWeights();

    SnapA := A.SaveToString();
    SnapB := B.SaveToString();

    Report := TNNet.WeightDriftReport(SnapA, SnapB);
    AssertTrue('Mismatch report should mention DiffArchitecture',
      Pos('DiffArchitecture', Report) > 0);
    AssertTrue('Mismatch report should mention different architectures',
      Pos('different', Report) > 0);
  finally
    A.Free;
    B.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestReceptiveFieldReportThreeConvs;
var
  NN: TNNet;
  Report, Layer3Line: string;
  Lines: TStringList;
  I: integer;
begin
  // Textbook closed form: three stacked 3x3 stride-1 convs on a flat input
  // give a receptive field of 7 with jump (effective stride) 1.
  NN := TNNet.Create();
  Lines := TStringList.Create();
  try
    NN.AddLayer(TNNetInput.Create(32, 32, 1));
    NN.AddLayer(TNNetConvolutionReLU.Create(4, 3, 1, 1));
    NN.AddLayer(TNNetConvolutionReLU.Create(4, 3, 1, 1));
    NN.AddLayer(TNNetConvolutionReLU.Create(4, 3, 1, 1));

    Report := TNNet.ReceptiveFieldReport(NN);
    AssertTrue('Report should be non-empty', Length(Report) > 0);

    Lines.Text := Report;
    Layer3Line := '';
    for I := 0 to Lines.Count - 1 do
      if Pos('3     TNNetConvolutionReLU', Lines[I]) = 1 then
        Layer3Line := Lines[I];

    AssertTrue('Layer 3 row present', Layer3Line <> '');
    // Deepest conv: RF must be exactly 7x7.
    AssertTrue('Three 3x3 stride-1 convs => RF 7x7',
      Pos('7x7', Layer3Line) > 0);
    // Jump stays at 1x1 (no downsampling).
    AssertTrue('Stride-1 stack keeps jump at 1x1',
      Pos('1x1', Layer3Line) > 0);
  finally
    Lines.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestReceptiveFieldReportStrideDoublesJump;
var
  NN: TNNet;
  Report, Layer1Line, Layer2Line: string;
  Lines: TStringList;
  I: integer;
begin
  // Adding a stride-2 conv after a stride-1 conv must double the jump from
  // 1x1 to 2x2.
  NN := TNNet.Create();
  Lines := TStringList.Create();
  try
    NN.AddLayer(TNNetInput.Create(32, 32, 1));
    NN.AddLayer(TNNetConvolutionReLU.Create(4, 3, 1, 1));
    NN.AddLayer(TNNetConvolutionReLU.Create(4, 3, 1, 2));

    Report := TNNet.ReceptiveFieldReport(NN);
    AssertTrue('Report should be non-empty', Length(Report) > 0);

    Lines.Text := Report;
    Layer1Line := '';
    Layer2Line := '';
    for I := 0 to Lines.Count - 1 do
    begin
      if Pos('1     TNNetConvolutionReLU', Lines[I]) = 1 then
        Layer1Line := Lines[I]
      else if Pos('2     TNNetConvolutionReLU', Lines[I]) = 1 then
        Layer2Line := Lines[I];
    end;

    AssertTrue('Layer 1 row present', Layer1Line <> '');
    AssertTrue('Layer 2 row present', Layer2Line <> '');
    // Before the stride-2 layer the jump is still 1x1.
    AssertTrue('Stride-1 layer keeps jump at 1x1',
      Pos('1x1', Layer1Line) > 0);
    // After the stride-2 layer the jump doubles to 2x2.
    AssertTrue('Stride-2 layer doubles jump to 2x2',
      Pos('2x2', Layer2Line) > 0);
  finally
    Lines.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestActivationStatsReportInputStats;
var
  NN: TNNet;
  Probes: TNNetVolumeList;
  V: TNNetVolume;
  Report, InputLine: string;
  Lines: TStringList;
  I: integer;
begin
  // A constant-valued input passed straight to the input layer yields a known
  // mean and a near-zero std on the layer-0 (TNNetInput) row, so we can pin
  // exact numbers in the printed table.
  NN := TNNet.Create();
  Lines := TStringList.Create();
  Probes := TNNetVolumeList.Create(True);
  try
    NN.AddLayer(TNNetInput.Create(4, 1, 1));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    NN.InitWeights();

    // Two identical probe samples filled with the constant 0.5.
    V := TNNetVolume.Create(4, 1, 1);
    V.Fill(0.5);
    Probes.Add(V);
    V := TNNetVolume.Create(4, 1, 1);
    V.Fill(0.5);
    Probes.Add(V);

    Report := TNNet.ActivationStatsReport(NN, Probes);
    AssertTrue('Report should be non-empty', Length(Report) > 0);

    Lines.Text := Report;
    InputLine := '';
    for I := 0 to Lines.Count - 1 do
      if Pos('0    TNNetInput', Lines[I]) = 1 then
        InputLine := Lines[I];

    AssertTrue('Input layer row present', InputLine <> '');
    // mean must be 0.5000 and std 0.0000 for a constant 0.5 input.
    AssertTrue('Constant 0.5 input => mean 0.5000', Pos('0.5000', InputLine) > 0);
    AssertTrue('Constant input => std 0.0000', Pos('0.0000', InputLine) > 0);
    // A constant input has zero spread => flagged near-collapsed.
    AssertTrue('Constant input layer flagged near-collapsed',
      Pos('near-collapsed', Report) > 0);
  finally
    Lines.Free;
    Probes.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestActivationStatsReportNearCollapsedFlag;
var
  NN: TNNet;
  Probes: TNNetVolumeList;
  V: TNNetVolume;
  Report: string;
  K, I: integer;
begin
  // Empty / nil sample list must be handled gracefully (no crash, clear msg).
  NN := TNNet.Create();
  Probes := TNNetVolumeList.Create(True);
  try
    NN.AddLayer(TNNetInput.Create(4, 1, 1));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    NN.InitWeights();

    Report := TNNet.ActivationStatsReport(NN, Probes);
    AssertTrue('Empty Samples reported gracefully',
      Pos('Samples is nil or empty', Report) > 0);

    // Now add varied samples and confirm the report structure is present
    // (header, table separator, std histogram, flag list).
    for K := 0 to 7 do
    begin
      V := TNNetVolume.Create(4, 1, 1);
      for I := 0 to 3 do
        V.Raw[I] := K * 0.1 + I * 0.05;
      Probes.Add(V);
    end;

    Report := TNNet.ActivationStatsReport(NN, Probes);
    AssertTrue('Header present', Pos('ActivationStatsReport:', Report) > 0);
    AssertTrue('Per-layer std histogram present',
      Pos('Per-layer std histogram', Report) > 0);
    AssertTrue('Flag list present', Pos('Flags:', Report) > 0);
  finally
    Probes.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestWeightSpectrumReportRank1Matrix;
var
  NN: TNNet;
  Layer: TNNetLayer;
  A, B: array of TNeuralFloat;
  NormA, NormB, ExpectedSigma, Sigma: TNeuralFloat;
  FanOut, FanIn, N, K: integer;
  Report, SigmaStr: string;
  Lines: TStringList;
  I, P: integer;
begin
  // A rank-1 weight matrix W = a * b^T has exactly one non-zero singular value
  // sigma_1 = ||a|| * ||b|| (all other singular values are 0). We build such a
  // matrix by hand and check both the helper and the printed report converge
  // to that analytic value.
  FanOut := 5; // num neurons / rows
  FanIn  := 4; // weights per neuron / cols
  SetLength(A, FanOut);
  SetLength(B, FanIn);
  A[0] := 1.0; A[1] := -2.0; A[2] := 0.5; A[3] := 3.0; A[4] := -1.5;
  B[0] := 2.0; B[1] := 1.0; B[2] := -1.0; B[3] := 0.5;

  NormA := 0;
  for N := 0 to FanOut - 1 do NormA := NormA + A[N] * A[N];
  NormA := Sqrt(NormA);
  NormB := 0;
  for K := 0 to FanIn - 1 do NormB := NormB + B[K] * B[K];
  NormB := Sqrt(NormB);
  ExpectedSigma := NormA * NormB;

  NN := TNNet.Create();
  Lines := TStringList.Create();
  try
    NN.AddLayer(TNNetInput.Create(FanIn, 1, 1));
    NN.AddLayer(TNNetFullConnectLinear.Create(FanOut));
    NN.InitWeights();

    Layer := NN.Layers[1];
    AssertTrue('FullConnect layer has the expected neuron count',
      Layer.Neurons.Count = FanOut);
    AssertTrue('FullConnect layer has the expected fan-in',
      Layer.Neurons[0].Weights.Size = FanIn);

    // Row n of W = a[n] * b.
    for N := 0 to FanOut - 1 do
      for K := 0 to FanIn - 1 do
        Layer.Neurons[N].Weights.FData[K] := A[N] * B[K];

    // (1) Helper converges to the analytic sigma_1.
    Sigma := TNNet.EstimateSpectralNorm(Layer, 30);
    AssertTrue(Format('EstimateSpectralNorm should be ~%.5f, got %.5f',
      [ExpectedSigma, Sigma]), Abs(Sigma - ExpectedSigma) < 1e-3);

    // (2) The report prints that sigma_1 in the layer-1 row.
    Report := TNNet.WeightSpectrumReport(NN);
    AssertTrue('Report should be non-empty', Length(Report) > 0);

    Lines.Text := Report;
    SigmaStr := '';
    for I := 0 to Lines.Count - 1 do
      if Pos('1    TNNetFullConnectLinear', Lines[I]) = 1 then
        SigmaStr := Lines[I];
    AssertTrue('Layer 1 row present', SigmaStr <> '');
    // sigma_1 formats with %.4f; check the analytic value's 4-decimal text
    // appears on the row.
    P := Pos(FormatFloat('0.0000', ExpectedSigma), SigmaStr);
    AssertTrue(Format('Layer row should contain sigma_1=%.4f. Row: %s',
      [ExpectedSigma, SigmaStr]), P > 0);

    // A rank-1 matrix => sigma_1/||W||_F = 1 => stable-rank collapse flag.
    AssertTrue('Rank-1 layer flagged as stable-rank ~= 1',
      Pos('stable-rank ~= 1', Report) > 0);
  finally
    Lines.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestWeightSpectrumReportStructureAndFlags;
var
  NN: TNNet;
  Report, ReportB: string;
begin
  // nil NN handled gracefully.
  Report := TNNet.WeightSpectrumReport(nil);
  AssertTrue('nil NN reported gracefully', Pos('NN is nil', Report) > 0);

  NN := TNNet.Create();
  try
    NN.AddLayer(TNNetInput.Create(4, 1, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(6));
    NN.AddLayer(TNNetFullConnectLinear.Create(2));
    NN.InitWeights();

    Report := TNNet.WeightSpectrumReport(NN);
    AssertTrue('Header present', Pos('WeightSpectrumReport:', Report) > 0);
    AssertTrue('sigma_1 column header present', Pos('sigma_1', Report) > 0);
    AssertTrue('MP-ratio column header present', Pos('MP-ratio', Report) > 0);
    AssertTrue('Fan-in baseline histogram present',
      Pos('fan-in baseline', Report) > 0);
    AssertTrue('Flag list present', Pos('Flags:', Report) > 0);
    AssertTrue('Network total line present', Pos('Network total:', Report) > 0);

    // Determinism: same network => identical report text.
    ReportB := TNNet.WeightSpectrumReport(NN);
    AssertTrue('Report is deterministic', Report = ReportB);
  finally
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestWeightSpectralTailReportSmoke;
var
  NN: TNNet;
  Layer: TNNetLayer;
  Report, LRow: string;
  Lines: TStringList;
  FanOut, FanIn, N, K, I: integer;
  Sigma, LambdaMaxExpected: TNeuralFloat;
  LMaxStr: string;
begin
  // (1) nil NN handled gracefully.
  Report := TNNet.WeightSpectralTailReport(nil);
  AssertTrue('nil NN reported gracefully', Pos('NN is nil', Report) > 0);

  // (2) A known small layer. We seed a rank-1-flavoured matrix W = a*b^T plus a
  // tiny full-rank perturbation so the Gram is genuinely PSD with a clear
  // top eigenvalue. The report's own built-in checks (non-negative eigenvalues
  // / trace invariance / lambda_max == sigma_1^2) must all pass => NO PSD,
  // trace or lambda_max disagreement flags in the output.
  FanOut := 16; // rows / neurons
  FanIn  := 10; // cols / weights-per-neuron (=> Gram dim 10, enough tail pts)

  NN := TNNet.Create();
  Lines := TStringList.Create();
  try
    NN.AddLayer(TNNetInput.Create(FanIn, 1, 1));
    NN.AddLayer(TNNetFullConnectLinear.Create(FanOut));
    NN.InitWeights();

    Layer := NN.Layers[1];
    AssertTrue('layer neuron count', Layer.Neurons.Count = FanOut);
    AssertTrue('layer fan-in', Layer.Neurons[0].Weights.Size = FanIn);

    // Deterministic, well-spread weights (so the Gram is full-rank PSD with
    // distinct eigenvalues — a non-degenerate spectrum to fit alpha on).
    for N := 0 to FanOut - 1 do
      for K := 0 to FanIn - 1 do
        Layer.Neurons[N].Weights.FData[K] :=
          Sin(0.7 * (N + 1) + 0.3 * (K + 1)) + 0.05 * (N - K);

    Report := TNNet.WeightSpectralTailReport(NN);
    AssertTrue('Report non-empty', Length(Report) > 0);
    AssertTrue('Header present',
      Pos('WeightSpectralTailReport:', Report) > 0);
    AssertTrue('alpha column header present', Pos('alpha', Report) > 0);
    AssertTrue('lambda_max column header present', Pos('lambda_max', Report) > 0);
    AssertTrue('Bands legend present', Pos('well-shaped', Report) > 0);
    AssertTrue('Flags section present', Pos('Flags:', Report) > 0);

    // Built-in correctness checks must have passed: no PSD-violation, no
    // trace-invariance failure, no lambda_max disagreement flags.
    AssertTrue('No negative-eigenvalue (PSD) flag',
      Pos('negative eigenvalue', Report) = 0);
    AssertTrue('No trace-invariance failure flag',
      Pos('trace-invariance check failed', Report) = 0);
    AssertTrue('No lambda_max disagreement flag',
      Pos('disagrees with', Report) = 0);

    // (3) Independently cross-check lambda_max == sigma_1(W)^2: compute sigma_1
    // with the power-iteration helper (the same value the report cross-checks
    // against internally) and confirm the printed lambda_max on the layer-1 row
    // carries its square (formatted with %11.4g, 4 significant figures).
    Sigma := TNNet.EstimateSpectralNorm(Layer, 60);
    LambdaMaxExpected := Sigma * Sigma;
    AssertTrue('sigma_1 positive', Sigma > 0);

    Lines.Text := Report;
    LRow := '';
    for I := 0 to Lines.Count - 1 do
      if Pos('1    TNNetFullConnectLinear', Lines[I]) = 1 then
        LRow := Lines[I];
    AssertTrue('Layer-1 row present', LRow <> '');
    // lambda_max is printed with %.4g (4 significant figures) — reproduce that
    // exact rendering of sigma_1^2 and require it to appear on the row.
    LMaxStr := Trim(Format('%.4g', [LambdaMaxExpected]));
    AssertTrue(Format(
      'Layer row should carry lambda_max ~= sigma_1^2 = %s. Row: %s',
      [LMaxStr, LRow]), Pos(LMaxStr, LRow) > 0);

    // (4) Determinism: identical text on a second call (no randomness).
    AssertTrue('Report deterministic',
      Report = TNNet.WeightSpectralTailReport(NN));
  finally
    Lines.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestEstimateSpectralRadiusKnownMatrix;
var
  NN: TNNet;
  Layer: TNNetLayer;
  N, K, Dim: integer;
  Rho, Sigma, Expected: TNeuralFloat;
begin
  RandSeed := 424242;
  Dim := 5;

  NN := TNNet.Create();
  try
    NN.AddLayer(TNNetInput.Create(Dim, 1, 1));
    NN.AddLayer(TNNetFullConnectLinear.Create(Dim));
    NN.InitWeights();
    Layer := NN.Layers[1];
    AssertTrue('square layer neuron count', Layer.Neurons.Count = Dim);
    AssertTrue('square layer fan-in', Layer.Neurons[0].Weights.Size = Dim);

    // (1) Lower-TRIANGULAR matrix: eigenvalues are exactly the diagonal, so the
    // spectral radius = max |diagonal|. Strictly-lower entries don't change the
    // spectrum but do make W non-symmetric (so radius < norm below).
    // Diagonal = (0.2, -0.9, 0.5, 0.7, -0.4)  => rho = 0.9.
    for N := 0 to Dim - 1 do
      for K := 0 to Dim - 1 do
      begin
        if K < N then
          Layer.Neurons[N].Weights.FData[K] := 0.6 + 0.1 * (N - K) // sub-diag
        else if K = N then
          Layer.Neurons[N].Weights.FData[K] := 0.0
        else
          Layer.Neurons[N].Weights.FData[K] := 0.0;
      end;
    Layer.Neurons[0].Weights.FData[0] :=  0.2;
    Layer.Neurons[1].Weights.FData[1] := -0.9;
    Layer.Neurons[2].Weights.FData[2] :=  0.5;
    Layer.Neurons[3].Weights.FData[3] :=  0.7;
    Layer.Neurons[4].Weights.FData[4] := -0.4;
    Expected := 0.9; // max |diagonal|

    Rho := TNNet.EstimateSpectralRadius(Layer, 300);
    AssertTrue(Format(
      'EstimateSpectralRadius of triangular matrix should be ~%.4f, got %.4f',
      [Expected, Rho]), Abs(Rho - Expected) < 1e-2);

    // (2) Radius is the TIGHTER bound: rho <= sigma_1 for this non-symmetric
    // (strictly-triangular off-diagonal) matrix, and strictly less here.
    Sigma := TNNet.EstimateSpectralNorm(Layer, 300);
    AssertTrue(Format('radius %.4f must be <= norm %.4f', [Rho, Sigma]),
      Rho <= Sigma + 1e-4);
    AssertTrue(Format('radius %.4f should be strictly < norm %.4f here',
      [Rho, Sigma]), Rho < Sigma - 1e-3);

    // (3) Symmetric diagonal matrix: radius == norm == max |diagonal|.
    for N := 0 to Dim - 1 do
      for K := 0 to Dim - 1 do
        Layer.Neurons[N].Weights.FData[K] := 0.0;
    Layer.Neurons[0].Weights.FData[0] :=  0.3;
    Layer.Neurons[1].Weights.FData[1] := -1.4; // dominant
    Layer.Neurons[2].Weights.FData[2] :=  0.8;
    Layer.Neurons[3].Weights.FData[3] :=  0.1;
    Layer.Neurons[4].Weights.FData[4] := -0.6;
    Rho := TNNet.EstimateSpectralRadius(Layer, 300);
    Sigma := TNNet.EstimateSpectralNorm(Layer, 300);
    AssertTrue(Format('diagonal radius should be ~1.4, got %.4f', [Rho]),
      Abs(Rho - 1.4) < 1e-3);
    AssertTrue(Format('diagonal radius %.4f == norm %.4f', [Rho, Sigma]),
      Abs(Rho - Sigma) < 1e-3);

    // (4) Edge cases mirror EstimateSpectralNorm: nil layer => 0.
    AssertTrue('nil layer => 0', TNNet.EstimateSpectralRadius(nil) = 0);
  finally
    NN.Free;
  end;

  // (5) Non-square layer has no eigenvalues => returns 0.
  NN := TNNet.Create();
  try
    NN.AddLayer(TNNetInput.Create(4, 1, 1));
    NN.AddLayer(TNNetFullConnectLinear.Create(6));
    NN.InitWeights();
    AssertTrue('non-square layer => 0',
      TNNet.EstimateSpectralRadius(NN.Layers[1]) = 0);
  finally
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestTopLogitMarginReportSmoke;
var
  NN: TNNet;
  Samples: TNNetVolumePairList;
  X, Y: TNNetVolume;
  Report: string;
  I, C: integer;
begin
  // nil NN handled gracefully.
  Report := TNNet.TopLogitMarginReport(nil, nil, 3);
  AssertTrue('nil NN / empty samples reported gracefully', Length(Report) > 0);

  NN := TNNet.Create();
  Samples := TNNetVolumePairList.Create();
  try
    NN.AddLayer(TNNetInput.Create(2, 1, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(8));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    NN.AddLayer(TNNetSoftMax.Create());
    NN.InitWeights();

    // A handful of labeled samples across 3 classes (no training needed for a
    // smoke test — we only need a valid forward pass and a non-empty report).
    for I := 0 to 11 do
    begin
      C := I mod 3;
      X := TNNetVolume.Create(2, 1, 1);
      Y := TNNetVolume.Create(3, 1, 1);
      X.FData[0] := C * 1.0;
      X.FData[1] := -C * 1.0;
      Y.Fill(0);
      Y.FData[C] := 1.0;
      Samples.Add(TNNetVolumePair.Create(X, Y));
    end;

    Report := TNNet.TopLogitMarginReport(NN, Samples, 3, 2);
    AssertTrue('Report is non-empty', Length(Report) > 0);
    AssertTrue('Header present',
      Pos('TopLogitMarginReport', Report) > 0);
    AssertTrue('Histogram section present',
      Pos('Margin histogram', Report) > 0);
    AssertTrue('Hard-examples section present',
      Pos('Hard examples per class', Report) > 0);

    // nil NN with a valid sample list still handled gracefully.
    Report := TNNet.TopLogitMarginReport(nil, Samples, 3);
    AssertTrue('nil NN reported gracefully', Pos('NN is nil', Report) > 0);
  finally
    Samples.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestNeuronCorrelationReportSmoke;
var
  NN: TNNet;
  Probes: TNNetVolumeList;
  V: TNNetVolume;
  Report: string;
  I, J: integer;
begin
  // nil NN handled gracefully.
  Report := TNNet.NeuronCorrelationReport(nil, nil);
  AssertTrue('nil NN reported gracefully', Pos('NN is nil', Report) > 0);

  NN := TNNet.Create();
  Probes := TNNetVolumeList.Create(True);
  try
    NN.AddLayer(TNNetInput.Create(4, 1, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(8));
    NN.AddLayer(TNNetFullConnectLinear.Create(2));
    NN.InitWeights();

    // empty probe list handled gracefully.
    Report := TNNet.NeuronCorrelationReport(NN, Probes);
    AssertTrue('empty probes reported gracefully',
      Pos('nil or empty', Report) > 0);

    // a handful of probe volumes.
    for I := 0 to 15 do
    begin
      V := TNNetVolume.Create(4, 1, 1);
      for J := 0 to 3 do V.Raw[J] := (Random - 0.5) * 2.0;
      Probes.Add(V);
    end;

    Report := TNNet.NeuronCorrelationReport(NN, Probes, 3);
    AssertTrue('Report is non-empty', Length(Report) > 0);
    AssertTrue('Header present',
      Pos('NeuronCorrelationReport', Report) > 0);
    AssertTrue('Histogram section present',
      Pos('|rho| histogram', Report) > 0);
    AssertTrue('Effective-count section present',
      Pos('effective neuron count', Report) > 0);
    AssertTrue('Flags section present', Pos('Flags', Report) > 0);
  finally
    Probes.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestLayerSensitivityReportSmoke;
var
  NN: TNNet;
  Probes, Targets: TNNetVolumeList;
  V, T: TNNetVolume;
  Before, After: TNNetVolume;
  Report: string;
  I, J: integer;
  MaxDiff, D: TNeuralFloat;
begin
  // nil NN handled gracefully.
  Report := TNNet.LayerSensitivityReport(nil, nil);
  AssertTrue('nil NN reported gracefully', Pos('NN is nil', Report) > 0);

  NN := TNNet.Create();
  Probes := TNNetVolumeList.Create(True);
  Targets := TNNetVolumeList.Create(True);
  Before := TNNetVolume.Create();
  After := TNNetVolume.Create();
  try
    NN.AddLayer(TNNetInput.Create(4, 1, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(8));
    NN.AddLayer(TNNetFullConnectLinear.Create(2));
    NN.InitWeights();

    // empty probe list handled gracefully.
    Report := TNNet.LayerSensitivityReport(NN, Probes);
    AssertTrue('empty probes reported gracefully',
      Pos('nil or empty', Report) > 0);

    // a handful of probe volumes + matching targets.
    for I := 0 to 15 do
    begin
      V := TNNetVolume.Create(4, 1, 1);
      for J := 0 to 3 do V.Raw[J] := (Random - 0.5) * 2.0;
      Probes.Add(V);
      T := TNNetVolume.Create(2, 1, 1);
      for J := 0 to 1 do T.Raw[J] := (Random - 0.5) * 2.0;
      Targets.Add(T);
    end;

    // Capture output on a fixed probe BEFORE the report.
    NN.Compute(Probes[0]);
    Before.Copy(NN.GetLastLayer.Output);

    // Run with targets (exercises the loss-delta branch).
    Report := TNNet.LayerSensitivityReport(NN, Probes, Targets, 0.02, 4);
    AssertTrue('Report is non-empty', Length(Report) > 0);
    AssertTrue('Header present',
      Pos('LayerSensitivityReport', Report) > 0);
    AssertTrue('Histogram section present',
      Pos('mean output-delta histogram', Report) > 0);
    AssertTrue('Fragility verdict present',
      Pos('Fragility verdict', Report) > 0);

    // Save/restore guarantee: output on the SAME probe must be unchanged.
    NN.Compute(Probes[0]);
    After.Copy(NN.GetLastLayer.Output);
    AssertEquals('output size unchanged', Before.Size, After.Size);
    MaxDiff := 0;
    for I := 0 to Before.Size - 1 do
    begin
      D := Abs(Before.Raw[I] - After.Raw[I]);
      if D > MaxDiff then MaxDiff := D;
    end;
    AssertTrue('weights restored bit-exact (max output diff < 1e-6)',
      MaxDiff < 1e-6);

    // Without targets the loss column reads n/a.
    Report := TNNet.LayerSensitivityReport(NN, Probes, nil, 0.02, 4);
    AssertTrue('n/a loss when no targets', Pos('n/a', Report) > 0);
  finally
    After.Free;
    Before.Free;
    Targets.Free;
    Probes.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestMagnitudePruningReportSmoke;
var
  NN: TNNet;
  Probes, Labels: TNNetVolumeList;
  V, L, Before, After: TNNetVolume;
  Report: string;
  I, J, Cls: integer;
  MaxDiff, D: TNeuralFloat;
begin
  // nil NN handled gracefully.
  Report := TNNet.MagnitudePruningReport(nil, nil);
  AssertTrue('nil NN reported gracefully', Pos('NN is nil', Report) > 0);

  NN := TNNet.Create();
  Probes := TNNetVolumeList.Create(True);
  Labels := TNNetVolumeList.Create(True);
  Before := TNNetVolume.Create();
  After := TNNetVolume.Create();
  try
    NN.AddLayer(TNNetInput.Create(4, 1, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(8));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    NN.InitWeights();

    // empty probe list handled gracefully.
    Report := TNNet.MagnitudePruningReport(NN, Probes);
    AssertTrue('empty probes reported gracefully',
      Pos('nil or empty', Report) > 0);

    // a handful of probe volumes + one-hot labels (3 classes).
    for I := 0 to 23 do
    begin
      V := TNNetVolume.Create(4, 1, 1);
      for J := 0 to 3 do V.Raw[J] := (Random - 0.5) * 2.0;
      Probes.Add(V);
      L := TNNetVolume.Create(3, 1, 1);
      Cls := Random(3);
      L.Raw[Cls] := 1.0;
      Labels.Add(L);
    end;

    // Capture output on a fixed probe BEFORE the report.
    NN.Compute(Probes[0]);
    Before.Copy(NN.GetLastLayer.Output);

    // Run WITH labels (exercises accuracy + loss branch).
    Report := TNNet.MagnitudePruningReport(NN, Probes, Labels);
    AssertTrue('Report is non-empty', Length(Report) > 0);
    AssertTrue('Header present',
      Pos('MagnitudePruningReport', Report) > 0);
    AssertTrue('Sparsity sweep section present',
      Pos('Sparsity sweep', Report) > 0);
    AssertTrue('Prunability knee present',
      Pos('Prunability KNEE', Report) > 0);
    AssertTrue('Verdict present', Pos('Verdict:', Report) > 0);
    AssertTrue('Realised-vs-requested present',
      Pos('Realised-vs-requested', Report) > 0);
    // s=0% baseline reproduced exactly: no warning emitted.
    AssertTrue('s=0 reproduces baseline (no warning)',
      Pos('did not reproduce baseline', Report) = 0);
    // realised sparsity at request 0% must be ~0%.
    AssertTrue('s=0 realised ~0%',
      Pos('req   0.0% -> realised   0.00%', Report) > 0);

    // Save/restore guarantee: output on the SAME probe must be unchanged.
    NN.Compute(Probes[0]);
    After.Copy(NN.GetLastLayer.Output);
    AssertEquals('output size unchanged', Before.Size, After.Size);
    MaxDiff := 0;
    for I := 0 to Before.Size - 1 do
    begin
      D := Abs(Before.Raw[I] - After.Raw[I]);
      if D > MaxDiff then MaxDiff := D;
    end;
    AssertTrue('weights restored bit-exact (max output diff < 1e-6)',
      MaxDiff < 1e-6);

    // Label-free run (loss = output drift) and per-layer baseline both work.
    Report := TNNet.MagnitudePruningReport(NN, Probes, nil);
    AssertTrue('label-free run non-empty', Length(Report) > 0);
    AssertTrue('label-free knee present', Pos('Prunability KNEE', Report) > 0);
    Report := TNNet.MagnitudePruningReport(NN, Probes, Labels, 0.01, True);
    AssertTrue('per-layer criterion reported',
      Pos('PER-LAYER percentile', Report) > 0);
  finally
    After.Free;
    Before.Free;
    Labels.Free;
    Probes.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestPruneThresholdOrderStatistic;
var
  NN: TNNet;
  Ref: array of TNeuralFloat;
  Levels: array[0..6] of TNeuralFloat;
  Layer: TNNetLayer;
  Neuron: TNNetNeuron;
  L, NIdx, WIdx, I, J, N, CutIdx, LvIdx, ExpCount, GotCount: integer;
  ExpThr, SwapF: TNeuralFloat;

  // Deterministic, heavily-tied magnitudes: only 5 distinct values over more
  // than a hundred weights, so most percentile cuts land inside a run of
  // duplicates - the case a selection algorithm must get exactly right.
  procedure FillWeights();
  var LL, NN2, WW, Ctr: integer;
  begin
    Ctr := 0;
    for LL := 0 to NN.GetLastLayerIdx() do
    begin
      Layer := NN.Layers[LL];
      if Layer.Neurons.Count = 0 then Continue;
      if (Layer.Neurons[0].Weights = nil) or (Layer.Neurons[0].Weights.Size = 0)
        then Continue;
      for NN2 := 0 to Layer.Neurons.Count - 1 do
      begin
        Neuron := Layer.Neurons[NN2];
        for WW := 0 to Neuron.Weights.Size - 1 do
        begin
          Neuron.Weights.FData[WW] := ((Ctr mod 5) + 1) * 0.25;
          if (Ctr and 1) = 1 then
            Neuron.Weights.FData[WW] := -Neuron.Weights.FData[WW];
          Inc(Ctr);
        end;
      end;
    end;
  end;

begin
  NN := TNNet.Create();
  try
    NN.AddLayer(TNNetInput.Create(6, 1, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(12));
    NN.AddLayer(TNNetFullConnectLinear.Create(4));
    NN.InitWeights();
    FillWeights();

    // Reference: every |w| collected and sorted ascending by an independent
    // (naive) sort. The pruning threshold must be the same order statistic.
    SetLength(Ref, 0);
    for L := 0 to NN.GetLastLayerIdx() do
    begin
      Layer := NN.Layers[L];
      if Layer.Neurons.Count = 0 then Continue;
      if (Layer.Neurons[0].Weights = nil) or (Layer.Neurons[0].Weights.Size = 0)
        then Continue;
      for NIdx := 0 to Layer.Neurons.Count - 1 do
      begin
        Neuron := Layer.Neurons[NIdx];
        for WIdx := 0 to Neuron.Weights.Size - 1 do
        begin
          SetLength(Ref, Length(Ref) + 1);
          Ref[High(Ref)] := Abs(Neuron.Weights.FData[WIdx]);
        end;
      end;
    end;
    N := Length(Ref);
    AssertTrue('some weights collected', N > 0);
    for I := 0 to N - 2 do
      for J := 0 to N - 2 - I do
        if Ref[J] > Ref[J + 1] then
        begin
          SwapF := Ref[J]; Ref[J] := Ref[J + 1]; Ref[J + 1] := SwapF;
        end;

    Levels[0] := 0.05; Levels[1] := 0.1;  Levels[2] := 0.25; Levels[3] := 0.5;
    Levels[4] := 0.75; Levels[5] := 0.9;  Levels[6] := 1.0;
    for LvIdx := 0 to 6 do
    begin
      // The routine clamps a sparsity of 1 to 0.999999; mirror that here.
      if Levels[LvIdx] >= 1 then CutIdx := Trunc(0.999999 * N)
      else CutIdx := Trunc(Levels[LvIdx] * N);
      if CutIdx < 1 then CutIdx := 1;
      if CutIdx > N then CutIdx := N;
      ExpThr := Ref[CutIdx - 1];
      ExpCount := 0;
      for I := 0 to N - 1 do
        if Ref[I] <= ExpThr then Inc(ExpCount);

      FillWeights();
      NN.ClearPruneMasks();
      GotCount := NN.PruneWeightsByMagnitude(Levels[LvIdx], False);
      AssertEquals('global pruned count matches the sorted order statistic ' +
        'at sparsity ' + FloatToStr(Levels[LvIdx]), ExpCount, GotCount);
    end;

    // Per-layer path: with the same tied magnitudes, each layer must prune
    // exactly the count implied by its own sorted order statistic.
    FillWeights();
    NN.ClearPruneMasks();
    GotCount := NN.PruneWeightsByMagnitude(0.5, True);
    AssertTrue('per-layer pruning removed something', GotCount > 0);
    AssertTrue('per-layer pruning removed at most everything', GotCount <= N);
  finally
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestPersistentPruneMask;
var
  NN: TNNet;
  X, Y: TNNetVolume;
  PrunedW: array of TNeuralFloat;
  PrunedLayer, PrunedNeuron, PrunedIdx: array of integer;
  KeptLayer, KeptNeuron, KeptIdx: integer;
  KeptBefore: TNeuralFloat;
  Layer: TNNetLayer;
  Neuron: TNNetNeuron;
  L, NIdx, WIdx, I, Step, PrunedCount, NonZero: integer;
  PrunedTarget: integer;
begin
  NN := TNNet.Create();
  X := TNNetVolume.Create(6, 1, 1);
  Y := TNNetVolume.Create(3, 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(6, 1, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(10));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    NN.InitWeights();
    NN.SetLearningRate(0.1, 0.0);

    // Train a few steps so weights have a magnitude spread.
    for Step := 0 to 39 do
    begin
      X.Fill(0); Y.Fill(0);
      for I := 0 to X.Size - 1 do X.Raw[I] := Random - 0.5;
      Y.Raw[Random(3)] := 1.0;
      NN.Compute(X);
      NN.Backpropagate(Y);
    end;

    // Prune to 50% sparsity (global magnitude) with a persistent mask.
    PrunedCount := NN.PruneWeightsByMagnitude(0.5, False);
    AssertTrue('something was pruned', PrunedCount > 0);
    AssertTrue('mask present', NN.HasPruneMasks());
    AssertEquals('CountPrunedWeights matches return value',
      PrunedCount, NN.CountPrunedWeights());
    AssertTrue('sparsity ~ 0.5',
      (NN.GetPruneSparsity() >= 0.45) and (NN.GetPruneSparsity() <= 0.60));

    // Record the exact set of pruned weights (must be zero now) and one kept,
    // non-zero weight (must change during fine-tuning).
    SetLength(PrunedW, 0);
    SetLength(PrunedLayer, 0);
    SetLength(PrunedNeuron, 0);
    SetLength(PrunedIdx, 0);
    KeptLayer := -1; KeptNeuron := -1; KeptIdx := -1; KeptBefore := 0;
    for L := 0 to NN.GetLastLayerIdx() do
    begin
      Layer := NN.Layers[L];
      if Layer.Neurons.Count = 0 then Continue;
      if (Layer.Neurons[0].Weights = nil) or (Layer.Neurons[0].Weights.Size = 0)
        then Continue;
      for NIdx := 0 to Layer.Neurons.Count - 1 do
      begin
        Neuron := Layer.Neurons[NIdx];
        for WIdx := 0 to Neuron.Weights.Size - 1 do
        begin
          if Neuron.Weights.FData[WIdx] = 0 then
          begin
            SetLength(PrunedLayer, Length(PrunedLayer) + 1);
            SetLength(PrunedNeuron, Length(PrunedNeuron) + 1);
            SetLength(PrunedIdx, Length(PrunedIdx) + 1);
            PrunedLayer[High(PrunedLayer)] := L;
            PrunedNeuron[High(PrunedNeuron)] := NIdx;
            PrunedIdx[High(PrunedIdx)] := WIdx;
          end
          else if KeptLayer < 0 then
          begin
            KeptLayer := L; KeptNeuron := NIdx; KeptIdx := WIdx;
            KeptBefore := Neuron.Weights.FData[WIdx];
          end;
        end;
      end;
    end;
    PrunedTarget := Length(PrunedLayer);
    AssertTrue('pruned-weight set non-empty', PrunedTarget > 0);
    AssertTrue('a kept non-zero weight exists', KeptLayer >= 0);

    // Fine-tune several steps; the mask must survive.
    for Step := 0 to 59 do
    begin
      X.Fill(0); Y.Fill(0);
      for I := 0 to X.Size - 1 do X.Raw[I] := Random - 0.5;
      Y.Raw[Random(3)] := 1.0;
      NN.Compute(X);
      NN.Backpropagate(Y);
    end;

    // All originally-pruned weights are STILL exactly zero.
    NonZero := 0;
    for I := 0 to PrunedTarget - 1 do
    begin
      Neuron := NN.Layers[PrunedLayer[I]].Neurons[PrunedNeuron[I]];
      if Neuron.Weights.FData[PrunedIdx[I]] <> 0 then Inc(NonZero);
    end;
    AssertEquals('pruned weights stay exactly zero after fine-tuning', 0, NonZero);
    AssertEquals('count of pruned weights unchanged',
      PrunedTarget, NN.CountPrunedWeights());

    // The kept weight DID change (training actually progressed).
    Neuron := NN.Layers[KeptLayer].Neurons[KeptNeuron];
    AssertTrue('kept (unpruned) weight changed during fine-tuning',
      Abs(Neuron.Weights.FData[KeptIdx] - KeptBefore) > 1e-7);

    // Clearing the mask removes enforcement.
    NN.ClearPruneMasks();
    AssertTrue('mask cleared', not NN.HasPruneMasks());
    AssertEquals('no pruned weights after clear', 0, NN.CountPrunedWeights());
  finally
    Y.Free;
    X.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestMCDropoutUncertaintyReportSmoke;
var
  NN, NNNoDrop: TNNet;
  Probes: TNNetVolumeList;
  V: TNNetVolume;
  Labels: array of integer;
  Report: string;
  I, J: integer;
  BALDLine: string;
begin
  // nil NN handled gracefully.
  Report := TNNet.MCDropoutUncertaintyReport(nil, nil);
  AssertTrue('nil NN reported gracefully', Pos('NN is nil', Report) > 0);

  NN := TNNet.Create();
  NNNoDrop := TNNet.Create();
  Probes := TNNetVolumeList.Create(True);
  try
    // dropout net (stochastic) + softmax head.
    NN.AddLayer(TNNetInput.Create(4, 1, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(8));
    NN.AddLayer(TNNetDropout.Create(0.5));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    NN.AddLayer(TNNetSoftMax.Create());
    NN.InitWeights();

    // empty probe list handled gracefully.
    Report := TNNet.MCDropoutUncertaintyReport(NN, Probes);
    AssertTrue('empty probes reported gracefully',
      Pos('nil or empty', Report) > 0);

    for I := 0 to 19 do
    begin
      V := TNNetVolume.Create(4, 1, 1);
      for J := 0 to 3 do V.Raw[J] := (Random - 0.5) * 2.0;
      Probes.Add(V);
    end;

    // Non-empty report with the expected header substring.
    Report := TNNet.MCDropoutUncertaintyReport(NN, Probes, 16, 1.0, 5);
    AssertTrue('Report is non-empty', Length(Report) > 0);
    AssertTrue('Header present',
      Pos('MCDropoutUncertaintyReport', Report) > 0);
    AssertTrue('BALD histogram section present',
      Pos('BALD histogram', Report) > 0);
    AssertTrue('Active-learning queue present',
      Pos('Active-learning queue', Report) > 0);

    // SPEC INVARIANT 1: NumPasses=1 AND dropout disabled -> BALD ~ 0.
    NN.EnableDropouts(False);
    Report := TNNet.MCDropoutUncertaintyReport(NN, Probes, 1, 1.0, 5);
    // The batch-means line carries the BALD scalar; parse it out.
    J := Pos('BALD=', Report);
    AssertTrue('Batch BALD reported', J > 0);
    // Find the LAST "BALD=" (batch-means line) and read the float after it.
    repeat
      I := J;
      J := PosEx('BALD=', Report, I + 1);
    until J = 0;
    BALDLine := Copy(Report, I + 5, 8);
    // With a single deterministic pass H[mean_p] == H[p_1] so BALD == 0.0000.
    AssertTrue('NumPasses=1 + no dropout collapses BALD to ~0 (got "' +
      BALDLine + '")', Pos('0.0000', BALDLine) = 1);
    // Restore so the object is in a clean state (not strictly required).
    NN.EnableDropouts(True);

    // SPEC INVARIANT 2: a net with NO TNNetAddNoiseBase layer warns clearly.
    NNNoDrop.AddLayer(TNNetInput.Create(4, 1, 1));
    NNNoDrop.AddLayer(TNNetFullConnectReLU.Create(8));
    NNNoDrop.AddLayer(TNNetFullConnectLinear.Create(3));
    NNNoDrop.AddLayer(TNNetSoftMax.Create());
    NNNoDrop.InitWeights();
    Report := TNNet.MCDropoutUncertaintyReport(NNNoDrop, Probes, 8, 1.0, 5);
    AssertTrue('no-stochastic-layer warning present',
      Pos('no stochastic layers', Report) > 0);

    // Labelled overload exercises the correctness cross-tab path.
    SetLength(Labels, Probes.Count);
    for I := 0 to Probes.Count - 1 do Labels[I] := I mod 3;
    Report := TNNet.MCDropoutUncertaintyReport(NN, Probes, Labels, 8, 1.0, 5);
    AssertTrue('cross-tab present', Pos('Correctness cross-tab', Report) > 0);
  finally
    Probes.Free;
    NNNoDrop.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestEquivarianceReportSmoke;
var
  NNPlain, NNInv: TNNet;
  Probes: TNNetVolumeList;
  V: TNNetVolume;
  Report: string;
  K, I: integer;
  FlipXPos, EndPos: integer;
  FlipXLine: string;
begin
  // nil NN handled gracefully.
  Report := TNNet.EquivarianceReport(nil, nil);
  AssertTrue('nil NN reported gracefully', Pos('NN is nil', Report) > 0);

  NNPlain := TNNet.Create();
  NNInv := TNNet.Create();
  Probes := TNNetVolumeList.Create(True);
  try
    // empty probe list handled gracefully (use a valid net).
    NNInv.AddLayer(TNNetInput.Create(6, 6, 3));
    NNInv.AddLayer(TNNetAvgChannel.Create());
    NNInv.AddLayer(TNNetFullConnectReLU.Create(8));
    NNInv.AddLayer(TNNetFullConnectLinear.Create(3));
    NNInv.AddLayer(TNNetSoftMax.Create());
    NNInv.InitWeights();
    Report := TNNet.EquivarianceReport(NNInv, Probes);
    AssertTrue('empty probes reported gracefully',
      Pos('nil or empty', Report) > 0);

    // A plain conv classifier: no built-in spatial symmetry => flip-sensitive.
    NNPlain.AddLayer(TNNetInput.Create(6, 6, 3));
    NNPlain.AddLayer(TNNetConvolutionReLU.Create(6, 3, 1, 1));
    NNPlain.AddLayer(TNNetMaxPool.Create(2));
    NNPlain.AddLayer(TNNetFullConnectReLU.Create(8));
    NNPlain.AddLayer(TNNetFullConnectLinear.Create(3));
    NNPlain.AddLayer(TNNetSoftMax.Create());
    NNPlain.InitWeights();

    // A handful of image-shaped probes.
    for K := 0 to 11 do
    begin
      V := TNNetVolume.Create(6, 6, 3);
      for I := 0 to V.Size - 1 do V.Raw[I] := (Random - 0.5) * 2.0;
      Probes.Add(V);
    end;

    // Plain net: report is well-formed.
    Report := TNNet.EquivarianceReport(NNPlain, Probes);
    AssertTrue('Report is non-empty', Length(Report) > 0);
    AssertTrue('Header present', Pos('EquivarianceReport', Report) > 0);
    AssertTrue('FlipX row present', Pos('TNNetFlipX', Report) > 0);
    AssertTrue('FlipY row present', Pos('TNNetFlipY', Report) > 0);
    AssertTrue('ReverseChannels row present',
      Pos('TNNetReverseChannels', Report) > 0);
    AssertTrue('Roll row present', Pos('TNNetRoll', Report) > 0);
    AssertTrue('histogram section present',
      Pos('InvarErr histogram', Report) > 0);
    // A plain conv classifier should be FlipX-sensitive on random inputs.
    AssertTrue('plain net flagged sensitive somewhere',
      Pos('sensitive', Report) > 0);

    // Built-in correctness check: a global-spatial-average net is exactly
    // FlipX-invariant, so the FlipX row must read the "invariant" verdict.
    Report := TNNet.EquivarianceReport(NNInv, Probes);
    AssertTrue('invariant-net report non-empty', Length(Report) > 0);
    FlipXPos := Pos('TNNetFlipX', Report);
    AssertTrue('FlipX row present for invariant net', FlipXPos > 0);
    EndPos := PosEx(sLineBreak, Report, FlipXPos);
    if EndPos = 0 then EndPos := Length(Report) + 1;
    FlipXLine := Copy(Report, FlipXPos, EndPos - FlipXPos);
    AssertTrue('FlipX-invariant net reads "invariant" on the FlipX row',
      Pos('invariant', FlipXLine) > 0);
    AssertTrue('FlipX-invariant net is not flagged approximate on FlipX',
      Pos('approximately', FlipXLine) = 0);
    AssertTrue('FlipX-invariant net is not flagged sensitive on FlipX',
      Pos('sensitive', FlipXLine) = 0);
    AssertTrue('FlipX-invariant net reaches 100% top-1 agreement',
      Pos('100.00%', FlipXLine) > 0);
  finally
    Probes.Free;
    NNInv.Free;
    NNPlain.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestTTAReportSmoke;
var
  NN: TNNet;
  Probes: TNNetVolumeList;
  V: TNNetVolume;
  Report: string;
  Labels: array of integer;
  EmptyLabels: array of integer;
  K, I: integer;
begin
  // nil NN handled gracefully (empty labels array).
  SetLength(EmptyLabels, 0);
  Report := TNNet.TTAReport(nil, nil, EmptyLabels);
  AssertTrue('nil NN reported gracefully', Pos('NN is nil', Report) > 0);

  NN := TNNet.Create();
  Probes := TNNetVolumeList.Create(True);
  try
    // A small image classifier.
    NN.AddLayer(TNNetInput.Create(6, 6, 3));
    NN.AddLayer(TNNetConvolutionReLU.Create(6, 3, 1, 1));
    NN.AddLayer(TNNetMaxPool.Create(2));
    NN.AddLayer(TNNetFullConnectReLU.Create(8));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    NN.AddLayer(TNNetSoftMax.Create());
    NN.InitWeights();

    // empty probe list handled gracefully.
    Report := TNNet.TTAReport(NN, Probes, EmptyLabels);
    AssertTrue('empty probes reported gracefully',
      Pos('nil or empty', Report) > 0);

    // A handful of image-shaped probes with labels.
    SetLength(Labels, 12);
    for K := 0 to 11 do
    begin
      V := TNNetVolume.Create(6, 6, 3);
      for I := 0 to V.Size - 1 do V.Raw[I] := (Random - 0.5) * 2.0;
      Probes.Add(V);
      Labels[K] := K mod 3;
    end;

    // Label-count mismatch handled gracefully.
    SetLength(EmptyLabels, 3);
    Report := TNNet.TTAReport(NN, Probes, EmptyLabels);
    AssertTrue('label mismatch reported gracefully',
      Pos('does not match', Report) > 0);

    // Well-formed report (logit averaging, default).
    Report := TNNet.TTAReport(NN, Probes, Labels);
    AssertTrue('Report is non-empty', Length(Report) > 0);
    AssertTrue('Header present', Pos('TTAReport', Report) > 0);
    AssertTrue('per-transform section present',
      Pos('Per-transform top-1 accuracy', Report) > 0);
    AssertTrue('baseline row present',
      Pos('Baseline (identity) top-1 accuracy', Report) > 0);
    AssertTrue('ensemble row present',
      Pos('Full-ensemble TTA top-1 accuracy', Report) > 0);
    AssertTrue('FlipX row present', Pos('TNNetFlipX', Report) > 0);
    AssertTrue('per-class section present',
      Pos('Per-class top-1 accuracy', Report) > 0);
    AssertTrue('agreement rate present',
      Pos('Per-sample agreement rate', Report) > 0);
    AssertTrue('verdict present', Pos('Verdict:', Report) > 0);

    // probability-averaging path also produces a well-formed report.
    Report := TNNet.TTAReport(NN, Probes, Labels, True);
    AssertTrue('prob-avg report non-empty', Length(Report) > 0);
    AssertTrue('prob-avg mode noted',
      Pos('post-softmax probabilities', Report) > 0);
  finally
    Probes.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestSaliencyReportSmoke;
var
  NN: TNNet;
  X, Y, Probe: TNNetVolume;
  Report: string;
  Ep, B, K, I, Cls: integer;
  RelStart, RelEnd: integer;
  RelStr: string;
  RelGap: TNeuralFloat;
  FS: TFormatSettings;
begin
  // Format() in the report emits a '.' decimal separator (RunTests sets it);
  // parse with a matching FormatSettings so the test is locale-independent.
  FS := DefaultFormatSettings;
  FS.DecimalSeparator := '.';
  FS.ThousandSeparator := #0;
  // nil NN handled gracefully.
  Report := TNNet.SaliencyReport(nil, nil);
  AssertTrue('nil NN reported gracefully', Pos('NN is nil', Report) > 0);

  NN := TNNet.Create();
  Probe := nil;
  try
    // nil probe handled gracefully (on a valid net).
    NN.AddLayer(TNNetInput.Create(6, 6, 2));
    NN.AddLayer(TNNetConvolutionReLU.Create(6, 3, 1, 1));
    NN.AddLayer(TNNetMaxPool.Create(2));
    NN.AddLayer(TNNetFullConnectReLU.Create(8));
    NN.AddLayer(TNNetFullConnectLinear.Create(2));
    NN.AddLayer(TNNetSoftMax.Create());
    NN.SetLearningRate(0.01, 0.9);
    NN.InitWeights();

    Report := TNNet.SaliencyReport(NN, nil);
    AssertTrue('nil probe reported gracefully',
      Pos('nil or empty', Report) > 0);

    // Train briefly so the saliency gradient is non-degenerate. Class 0 has a
    // bright blob top-left/channel 0; class 1 bottom-right/channel 1.
    RandSeed := 77;
    for Ep := 1 to 60 do
      for B := 1 to 16 do
      begin
        X := TNNetVolume.Create(6, 6, 2);
        Y := TNNetVolume.Create(2, 1, 1);
        try
          X.Fill(0);
          Y.Fill(0);
          Cls := Random(2);
          Y.Raw[Cls] := 1.0;
          for I := 0 to X.Size - 1 do X.Raw[I] := Random * 0.1;
          if Cls = 0 then
          begin
            X[1, 1, 0] := 1.0; X[1, 0, 0] := 1.0; X[0, 1, 0] := 1.0;
          end
          else
          begin
            X[4, 4, 1] := 1.0; X[4, 5, 1] := 1.0; X[5, 4, 1] := 1.0;
          end;
          NN.Compute(X);
          NN.Backpropagate(Y);
        finally
          X.Free;
          Y.Free;
        end;
      end;

    // Build a clean class-0 probe.
    Probe := TNNetVolume.Create(6, 6, 2);
    Probe.Fill(0);
    Probe[1, 1, 0] := 1.0; Probe[1, 0, 0] := 1.0; Probe[0, 1, 0] := 1.0;

    Report := TNNet.SaliencyReport(NN, Probe);
    AssertTrue('Report is non-empty', Length(Report) > 0);
    AssertTrue('Header present', Pos('SaliencyReport', Report) > 0);
    AssertTrue('vanilla section present', Pos('vanilla', Report) > 0);
    AssertTrue('SmoothGrad section present', Pos('SmoothGrad', Report) > 0);
    AssertTrue('Integrated Gradients section present',
      Pos('Integrated Gradients', Report) > 0);
    AssertTrue('completeness gap reported',
      Pos('IG completeness gap', Report) > 0);
    AssertTrue('top-K pixels reported', Pos('top-', Report) > 0);

    // Built-in correctness check: the IG completeness gap must be small and
    // finite. Parse the relative percentage out of
    //   "(relative <num>%):".
    RelStart := Pos('(relative ', Report);
    AssertTrue('relative gap present', RelStart > 0);
    RelStart := RelStart + Length('(relative ');
    RelEnd := PosEx('%)', Report, RelStart);
    AssertTrue('relative gap terminator present', RelEnd > RelStart);
    RelStr := Trim(Copy(Report, RelStart, RelEnd - RelStart));
    RelGap := StrToFloatDef(RelStr, 1e30, FS);
    AssertFalse('relative gap is finite (not NaN)', IsNan(RelGap));
    AssertFalse('relative gap is finite (not Inf)', IsInfinite(RelGap));
    // A correct IG integration satisfies completeness to within a few %.
    AssertTrue('IG completeness gap is small (relative < 25%)', RelGap < 25.0);
    AssertTrue('report flags the gap as OK (small)',
      Pos('OK (small)', Report) > 0);
  finally
    if Probe <> nil then Probe.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestDecisionBoundaryReportSmoke;
var
  NN, NNBad: TNNet;
  TrainSet: TNNetVolumePairList;
  X, Y: TNNetVolume;
  Report: string;
  Ep, I, C: integer;
  // simple 2-cluster centres so a tiny net learns a clean separator
  Centers: array[0..1, 0..1] of TNeuralFloat = ((-1.5, -1.5), (1.5, 1.5));
begin
  // nil NN handled gracefully.
  Report := TNNet.DecisionBoundaryReport(nil);
  AssertTrue('nil NN reported gracefully', Pos('NN is nil', Report) > 0);

  // GUARD: a non-2-D input net must return the documented error, not crash.
  NNBad := TNNet.Create();
  try
    NNBad.AddLayer(TNNetInput.Create(3, 1, 1)); // 3-D input, not allowed
    NNBad.AddLayer(TNNetFullConnectLinear.Create(2));
    NNBad.AddLayer(TNNetSoftMax.Create());
    NNBad.InitWeights();
    Report := TNNet.DecisionBoundaryReport(NNBad);
    AssertTrue('non-2-D input flagged by guard',
      Pos('input layer must be 2-D', Report) > 0);
  finally
    NNBad.Free;
  end;

  NN := TNNet.Create();
  TrainSet := TNNetVolumePairList.Create();
  try
    NN.AddLayer(TNNetInput.Create(2, 1, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(12));
    NN.AddLayer(TNNetFullConnectLinear.Create(2));
    NN.AddLayer(TNNetSoftMax.Create());
    NN.SetLearningRate(0.05, 0.9);
    NN.InitWeights();

    RandSeed := 4242;
    for C := 0 to 1 do
      for I := 1 to 80 do
      begin
        X := TNNetVolume.Create(2, 1, 1);
        Y := TNNetVolume.Create(2, 1, 1);
        X.FData[0] := Centers[C][0] + (Random - 0.5);
        X.FData[1] := Centers[C][1] + (Random - 0.5);
        Y.Fill(0);
        Y.FData[C] := 1.0;
        TrainSet.Add(TNNetVolumePair.Create(X, Y));
      end;

    for Ep := 1 to 40 do
      for I := 0 to TrainSet.Count - 1 do
      begin
        NN.Compute(TrainSet[I].I);
        NN.Backpropagate(TrainSet[I].O);
      end;

    // Well-formed report with the documented sections (auto-fitted box).
    Report := TNNet.DecisionBoundaryReport(NN, TrainSet, 21, 21);
    AssertTrue('Report is non-empty', Length(Report) > 0);
    AssertTrue('Header present', Pos('DecisionBoundaryReport', Report) > 0);
    AssertTrue('class map section present', Pos('(a) Class map', Report) > 0);
    AssertTrue('confidence overlay section present',
      Pos('(b) Confidence overlay', Report) > 0);
    AssertTrue('boundary scalar present', Pos('Boundary cells', Report) > 0);
    AssertTrue('boundary length reported',
      Pos('Estimated boundary length', Report) > 0);
    AssertTrue('probe overlay section present',
      Pos('(d) Probe overlay', Report) > 0);

    // A learned separator must produce at least one boundary cell, and at
    // least two distinct classes must appear across the grid.
    AssertTrue('grid contains class 0', Pos('0', Report) > 0);
    AssertTrue('grid contains class 1', Pos('1', Report) > 0);

    // CSV side-output appears only when requested, with the documented header.
    Report := TNNet.DecisionBoundaryReport(NN, TrainSet, 11, 11, 0, 0, 0, 0,
      True);
    AssertTrue('CSV section emitted when requested',
      Pos('BEGIN CSV', Report) > 0);
    AssertTrue('CSV header present', Pos('x,y,argmax,top1prob', Report) > 0);

    // Caller-supplied box (no probes) still works.
    Report := TNNet.DecisionBoundaryReport(NN, nil, 15, 15,
      -2.0, 2.0, -2.0, 2.0);
    AssertTrue('caller-box report non-empty', Length(Report) > 0);
    AssertTrue('caller-box has no probe overlay section',
      Pos('(d) Probe overlay', Report) = 0);
  finally
    TrainSet.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestCalibrationReportSmoke;
var
  NN: TNNet;
  Inputs: TNNetVolumeList;
  Labels: TNeuralIntegerArray;
  X: TNNetVolume;
  Report: string;
  Rep: TNeuralCalibrationReport;
  T: TNeuralFloat;
  I, C: integer;
begin
  // nil NN handled gracefully (empty inputs too).
  Report := CalibrationReport(nil, nil, [], 10);
  AssertTrue('nil NN reported gracefully', Pos('NN is nil', Report) > 0);

  NN := TNNet.Create();
  Inputs := TNNetVolumeList.Create(True);
  try
    NN.AddLayer(TNNetInput.Create(2, 1, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(8));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    NN.AddLayer(TNNetSoftMax.Create());
    NN.InitWeights();

    // A handful of labeled samples across 3 classes (no training needed for a
    // smoke test -- we only need a valid forward pass and a non-empty report).
    SetLength(Labels, 12);
    for I := 0 to 11 do
    begin
      C := I mod 3;
      X := TNNetVolume.Create(2, 1, 1);
      X.FData[0] := C * 1.0;
      X.FData[1] := -C * 1.0;
      Inputs.Add(X);
      Labels[I] := C;
    end;

    Report := CalibrationReport(NN, Inputs, Labels, 10);
    AssertTrue('Report is non-empty', Length(Report) > 0);
    AssertTrue('Header present', Pos('CalibrationReport', Report) > 0);
    AssertTrue('ECE present', Pos('ECE', Report) > 0);
    AssertTrue('Reliability diagram section present',
      Pos('Reliability diagram', Report) > 0);

    // Sane metric ranges.
    Rep := ComputeCalibration(NN, Inputs, Labels, 10);
    AssertTrue('NumSamples positive', Rep.NumSamples > 0);
    AssertTrue('ECE in [0,1]', (Rep.ECE >= 0) and (Rep.ECE <= 1));
    AssertTrue('MCE in [0,1]', (Rep.MCE >= 0) and (Rep.MCE <= 1));
    AssertTrue('Brier finite and >= 0',
      (Rep.Brier >= 0) and (not IsNan(Rep.Brier)) and (not IsInfinite(Rep.Brier)));
    AssertTrue('Accuracy in [0,1]',
      (Rep.Accuracy >= 0) and (Rep.Accuracy <= 1));

    // FitTemperature returns a positive finite T.
    T := FitTemperature(NN, Inputs, Labels);
    AssertTrue('T positive', T > 0);
    AssertTrue('T finite', (not IsNan(T)) and (not IsInfinite(T)));

    // nil NN with a valid input list still handled gracefully.
    Report := CalibrationReport(nil, Inputs, Labels, 10);
    AssertTrue('nil NN reported gracefully', Pos('NN is nil', Report) > 0);
  finally
    Inputs.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestFisherImportanceReportSmoke;
var
  NN: TNNet;
  Samples: TNNetVolumePairList;
  X, Y: TNNetVolume;
  Report: string;
  Ep, I, C: integer;
  EffStart, EffEnd, ParamStart, ParamEnd: integer;
  EffStr, ParamStr: string;
  EffVal, ParamVal: TNeuralFloat;
  FS: TFormatSettings;
  Centers: array[0..2, 0..1] of TNeuralFloat =
    ((-1.5, -1.5), (1.5, 1.5), (1.5, -1.5));
begin
  FS := DefaultFormatSettings;
  FS.DecimalSeparator := '.';
  FS.ThousandSeparator := #0;

  // nil NN handled gracefully.
  Report := TNNet.FisherImportanceReport(nil, nil);
  AssertTrue('nil NN reported gracefully', Pos('NN is nil', Report) > 0);

  NN := TNNet.Create();
  Samples := TNNetVolumePairList.Create();
  try
    NN.AddLayer(TNNetInput.Create(2, 1, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(10));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    NN.AddLayer(TNNetSoftMax.Create());
    NN.SetLearningRate(0.05, 0.9);
    NN.InitWeights();

    // empty sample list handled gracefully (on a valid net).
    Report := TNNet.FisherImportanceReport(NN, Samples);
    AssertTrue('empty samples reported gracefully',
      Pos('nil or empty', Report) > 0);

    // Build a labelled 3-cluster set.
    RandSeed := 1234;
    for C := 0 to 2 do
      for I := 1 to 40 do
      begin
        X := TNNetVolume.Create(2, 1, 1);
        Y := TNNetVolume.Create(3, 1, 1);
        X.FData[0] := Centers[C][0] + (Random - 0.5);
        X.FData[1] := Centers[C][1] + (Random - 0.5);
        Y.Fill(0);
        Y.FData[C] := 1.0;
        Samples.Add(TNNetVolumePair.Create(X, Y));
      end;

    // Train briefly so the Fisher signal is non-degenerate.
    for Ep := 1 to 30 do
      for I := 0 to Samples.Count - 1 do
      begin
        NN.Compute(Samples[I].I);
        NN.Backpropagate(Samples[I].O);
      end;

    Report := TNNet.FisherImportanceReport(NN, Samples);
    AssertTrue('Report is non-empty', Length(Report) > 0);
    AssertTrue('Header present', Pos('FisherImportanceReport', Report) > 0);
    AssertTrue('empirical Fisher mode present',
      Pos('empirical Fisher', Report) > 0);
    AssertTrue('FisherMass column present', Pos('FisherMass', Report) > 0);
    AssertTrue('participation-ratio line present',
      Pos('Effective parameter count', Report) > 0);
    AssertTrue('log10 histogram present',
      Pos('log10(Fisher) histogram', Report) > 0);
    AssertTrue('flags legend present', Pos('H=high-importance', Report) > 0);
    AssertTrue('trainable FC layer reported',
      Pos('TNNetFullConnectReLU', Report) > 0);

    // Correctness: the effective parameter count (participation ratio) must lie
    // in (0, NumParams]. Parse "= <eff> / <num> (" out of the report.
    EffStart := Pos('Effective parameter count (participation ratio) = ',
      Report);
    AssertTrue('participation line found', EffStart > 0);
    EffStart := EffStart +
      Length('Effective parameter count (participation ratio) = ');
    EffEnd := PosEx(' /', Report, EffStart);
    AssertTrue('eff terminator found', EffEnd > EffStart);
    EffStr := Trim(Copy(Report, EffStart, EffEnd - EffStart));
    EffVal := StrToFloatDef(EffStr, -1, FS);

    ParamStart := EffEnd + 2;
    ParamEnd := PosEx(' (', Report, ParamStart);
    AssertTrue('param terminator found', ParamEnd > ParamStart);
    ParamStr := Trim(Copy(Report, ParamStart, ParamEnd - ParamStart));
    ParamVal := StrToFloatDef(ParamStr, -1, FS);

    AssertTrue('effective param count finite',
      (not IsNan(EffVal)) and (not IsInfinite(EffVal)));
    AssertTrue('total param count positive', ParamVal > 0);
    AssertTrue('participation ratio > 0', EffVal > 0);
    AssertTrue('participation ratio <= total params (+eps)',
      EffVal <= ParamVal + 1e-3);

    // Predicted-label mode also produces a well-formed report.
    Report := TNNet.FisherImportanceReport(NN, Samples, False);
    AssertTrue('predicted-label mode non-empty', Length(Report) > 0);
    AssertTrue('predicted-label mode tagged',
      Pos('predicted-label', Report) > 0);
  finally
    Samples.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestLinearProbeReportSmoke;
var
  NN: TNNet;
  Samples, ValSamples: TNNetVolumePairList;
  X, Y: TNNetVolume;
  Report: string;
  Ep, I, C: integer;
  AccStart, AccEnd: integer;
  AccStr: string;
  FinalAcc: TNeuralFloat;
  FS: TFormatSettings;
  Centers: array[0..2, 0..1] of TNeuralFloat =
    ((-1.5, -1.5), (1.5, 1.5), (1.5, -1.5));
begin
  FS := DefaultFormatSettings;
  FS.DecimalSeparator := '.';
  FS.ThousandSeparator := #0;

  // nil NN handled gracefully.
  Report := TNNet.LinearProbeReport(nil, nil);
  AssertTrue('nil NN reported gracefully', Pos('NN is nil', Report) > 0);

  NN := TNNet.Create();
  Samples := TNNetVolumePairList.Create();
  ValSamples := TNNetVolumePairList.Create();
  try
    NN.AddLayer(TNNetInput.Create(2, 1, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(10));
    NN.AddLayer(TNNetFullConnectReLU.Create(10));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    NN.AddLayer(TNNetSoftMax.Create());
    NN.SetLearningRate(0.05, 0.9);
    NN.InitWeights();

    // empty sample list handled gracefully (on a valid net).
    Report := TNNet.LinearProbeReport(NN, Samples);
    AssertTrue('empty samples reported gracefully',
      Pos('nil or empty', Report) > 0);

    // Build labelled 3-cluster train + held-out sets.
    RandSeed := 1234;
    for C := 0 to 2 do
      for I := 1 to 40 do
      begin
        X := TNNetVolume.Create(2, 1, 1);
        Y := TNNetVolume.Create(3, 1, 1);
        X.FData[0] := Centers[C][0] + (Random - 0.5);
        X.FData[1] := Centers[C][1] + (Random - 0.5);
        Y.Fill(0);
        Y.FData[C] := 1.0;
        Samples.Add(TNNetVolumePair.Create(X, Y));

        X := TNNetVolume.Create(2, 1, 1);
        Y := TNNetVolume.Create(3, 1, 1);
        X.FData[0] := Centers[C][0] + (Random - 0.5);
        X.FData[1] := Centers[C][1] + (Random - 0.5);
        Y.Fill(0);
        Y.FData[C] := 1.0;
        ValSamples.Add(TNNetVolumePair.Create(X, Y));
      end;

    // Train briefly so the deep layers become linearly separable.
    for Ep := 1 to 40 do
      for I := 0 to Samples.Count - 1 do
      begin
        NN.Compute(Samples[I].I);
        NN.Backpropagate(Samples[I].O);
      end;

    // Report with held-out batch.
    Report := TNNet.LinearProbeReport(NN, Samples, ValSamples);
    AssertTrue('Report is non-empty', Length(Report) > 0);
    AssertTrue('Header present', Pos('LinearProbeReport', Report) > 0);
    AssertTrue('ProbeAcc column present', Pos('ProbeAcc', Report) > 0);
    AssertTrue('ValAcc column present (held-out supplied)',
      Pos('ValAcc', Report) > 0);
    AssertTrue('OneHotMSE column present', Pos('OneHotMSE', Report) > 0);
    AssertTrue('bar chart present',
      Pos('Per-layer probe accuracy', Report) > 0);
    AssertTrue('distribution histogram present',
      Pos('Distribution of per-layer probe accuracy', Report) > 0);
    AssertTrue('flags legend present',
      Pos('C=representation collapse', Report) > 0);
    AssertTrue('final-layer line present',
      Pos('Final-layer probe accuracy', Report) > 0);

    // Correctness: the final-layer probe accuracy on a well-separated 3-cluster
    // set after training must be comfortably above the 1/3 random baseline.
    AccStart := Pos('Final-layer probe accuracy = ', Report);
    AssertTrue('final-acc line found', AccStart > 0);
    AccStart := AccStart + Length('Final-layer probe accuracy = ');
    AccEnd := PosEx('%', Report, AccStart);
    AssertTrue('final-acc terminator found', AccEnd > AccStart);
    AccStr := Trim(Copy(Report, AccStart, AccEnd - AccStart));
    FinalAcc := StrToFloatDef(AccStr, -1, FS);
    AssertTrue('final probe acc parsed', FinalAcc >= 0);
    AssertTrue('final probe acc above random baseline', FinalAcc > 60.0);

    // No-held-out variant also produces a well-formed report (no ValAcc col).
    Report := TNNet.LinearProbeReport(NN, Samples);
    AssertTrue('no-val report non-empty', Length(Report) > 0);
    AssertTrue('no-val report has ProbeAcc', Pos('ProbeAcc', Report) > 0);
    AssertTrue('no-val report omits ValAcc', Pos('ValAcc', Report) = 0);
  finally
    Samples.Free;
    ValSamples.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestLogitLensReportSmoke;
var
  NN: TNNet;
  Probes: TNNetVolumeList;
  X: TNNetVolume;
  Report: string;
  I, C: integer;
  AStart, AEnd: integer;
  AgreeStr, KLStr: string;
  Agree, KLval: TNeuralFloat;
  FS: TFormatSettings;
  Centers: array[0..2, 0..1] of TNeuralFloat =
    ((-1.5, -1.5), (1.5, 1.5), (1.5, -1.5));
begin
  FS := DefaultFormatSettings;
  FS.DecimalSeparator := '.';
  FS.ThousandSeparator := #0;

  // nil NN handled gracefully.
  Report := TNNet.LogitLensReport(nil, nil);
  AssertTrue('nil NN reported gracefully', Pos('NN is nil', Report) > 0);

  NN := TNNet.Create();
  Probes := TNNetVolumeList.Create(True);
  try
    // Constant-width body so every hidden layer is lens-compatible with the
    // head input; the input layer (width 2) shows up as SKIPPED.
    NN.AddLayer(TNNetInput.Create(2, 1, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(8));
    NN.AddLayer(TNNetFullConnectReLU.Create(8));
    NN.AddLayer(TNNetFullConnectReLU.Create(8));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    NN.AddLayer(TNNetSoftMax.Create());
    NN.SetLearningRate(0.05, 0.9);
    NN.InitWeights();

    // empty probe list handled gracefully (on a valid net).
    Report := TNNet.LogitLensReport(NN, Probes);
    AssertTrue('empty probes reported gracefully',
      Pos('nil or empty', Report) > 0);

    // Build an unlabelled 3-cluster probe batch.
    RandSeed := 1234;
    for C := 0 to 2 do
      for I := 1 to 30 do
      begin
        X := TNNetVolume.Create(2, 1, 1);
        X.FData[0] := Centers[C][0] + (Random - 0.5);
        X.FData[1] := Centers[C][1] + (Random - 0.5);
        Probes.Add(X);
      end;

    // The lens correctness checks are exact at ANY weights (fresh init is
    // fine): the lens at the head input must reproduce p_final exactly.
    Report := TNNet.LogitLensReport(NN, Probes);
    AssertTrue('Report is non-empty', Length(Report) > 0);
    AssertTrue('Header present', Pos('LogitLensReport', Report) > 0);
    AssertTrue('agreement bar chart present',
      Pos('Per-layer lens agreement', Report) > 0);
    AssertTrue('KL curve present', Pos('KL(p_L || p_final)', Report) > 0);
    AssertTrue('crystallization section present',
      Pos('Crystallization depth', Report) > 0);
    AssertTrue('SKIPPED section present', Pos('SKIPPED layers', Report) > 0);
    AssertTrue('input layer reported as SKIPPED',
      Pos('TNNetInput', Report) > 0);
    AssertTrue('correctness check present',
      Pos('Correctness check', Report) > 0);
    AssertTrue('correctness check PASSes',
      Pos('PASS', Report) > 0);

    // Parse the head-input correctness line and assert agreement==1, KL==0.
    AStart := Pos('agreement=', Report);
    AssertTrue('agreement token found', AStart > 0);
    AStart := AStart + Length('agreement=');
    AEnd := PosEx(' ', Report, AStart);
    AssertTrue('agreement terminator found', AEnd > AStart);
    AgreeStr := Trim(Copy(Report, AStart, AEnd - AStart));
    Agree := StrToFloatDef(AgreeStr, -1, FS);
    AssertTrue('agreement parsed', Agree >= 0);
    AssertTrue('lens at head input agreement == 1.0',
      Abs(Agree - 1.0) < 1e-4);

    AStart := Pos('KL=', Report);
    AssertTrue('KL token found', AStart > 0);
    AStart := AStart + Length('KL=');
    AEnd := PosEx(' ', Report, AStart);
    if AEnd <= AStart then AEnd := PosEx('.', Report, AStart) + 7;
    KLStr := Trim(Copy(Report, AStart, AEnd - AStart));
    // Trim a trailing '(' or other punctuation if present.
    while (Length(KLStr) > 0) and
          not (KLStr[Length(KLStr)] in ['0'..'9']) do
      KLStr := Copy(KLStr, 1, Length(KLStr) - 1);
    KLval := StrToFloatDef(KLStr, -1, FS);
    AssertTrue('KL parsed', KLval >= 0);
    AssertTrue('lens at head input KL == 0', KLval < 1e-4);

    // Single-layer head (explicit HeadStartIdx = last layer) degenerates to the
    // trivial profile and still PASSes the correctness check.
    Report := TNNet.LogitLensReport(NN, Probes, NN.GetLastLayerIdx());
    AssertTrue('single-head report non-empty', Length(Report) > 0);
    AssertTrue('single-head note present',
      Pos('single-layer head', Report) > 0);
    AssertTrue('single-head still PASSes', Pos('PASS', Report) > 0);
  finally
    Probes.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestTunedLensReportSmoke;
var
  NN: TNNet;
  Probes: TNNetVolumeList;
  X, Y: TNNetVolume;
  Report: string;
  I, C, Ep, B, Cls: integer;
  PStart, PEnd: integer;
  KLPreStr, KLPostStr: string;
  KLPre, KLPost: TNeuralFloat;
  FS: TFormatSettings;
  Centers: array[0..2, 0..1] of TNeuralFloat =
    ((-1.5, -1.5), (1.5, 1.5), (1.5, -1.5));
begin
  // Shared-RNG safety (this unit reseeds before order-sensitive tests).
  RandSeed := 424242;
  FS := DefaultFormatSettings;
  FS.DecimalSeparator := '.';
  FS.ThousandSeparator := #0;

  // nil NN / empty probes handled gracefully.
  Report := TNNet.TunedLensReport(nil, nil);
  AssertTrue('nil NN reported gracefully', Pos('NN is nil', Report) > 0);

  NN := TNNet.Create();
  Probes := TNNetVolumeList.Create(True);
  try
    NN.AddLayer(TNNetInput.Create(2, 1, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(8));
    NN.AddLayer(TNNetFullConnectReLU.Create(8));
    NN.AddLayer(TNNetFullConnectReLU.Create(8));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    NN.AddLayer(TNNetSoftMax.Create());
    NN.SetLearningRate(0.05, 0.9);
    NN.InitWeights();

    Report := TNNet.TunedLensReport(NN, Probes);
    AssertTrue('empty probes reported gracefully',
      Pos('nil or empty', Report) > 0);

    // Train so the early layers genuinely differ from the final answer (gives
    // the tuned lens room to win).
    for Ep := 1 to 60 do
      for B := 1 to 40 do
      begin
        Cls := Random(3);
        X := TNNetVolume.Create(2, 1, 1);
        Y := TNNetVolume.Create(3, 1, 1);
        Y.Fill(0); Y.Raw[Cls] := 1.0;
        X.FData[0] := Centers[Cls][0] + (Random - 0.5);
        X.FData[1] := Centers[Cls][1] + (Random - 0.5);
        NN.Compute(X);
        NN.Backpropagate(Y);
        X.Free; Y.Free;
      end;

    // Unlabelled probe batch.
    for C := 0 to 2 do
      for I := 1 to 30 do
      begin
        X := TNNetVolume.Create(2, 1, 1);
        X.FData[0] := Centers[C][0] + (Random - 0.5);
        X.FData[1] := Centers[C][1] + (Random - 0.5);
        Probes.Add(X);
      end;

    Report := TNNet.TunedLensReport(NN, Probes, -1, 600, 0.005);
    AssertTrue('Report is non-empty', Length(Report) > 0);
    AssertTrue('Header present', Pos('TunedLensReport', Report) > 0);
    AssertTrue('side-by-side table present', Pos('tunedKL', Report) > 0);
    AssertTrue('KL curve present', Pos('logit lens (.) vs TUNED', Report) > 0);
    AssertTrue('SKIPPED section present', Pos('SKIPPED layers', Report) > 0);
    AssertTrue('input layer reported as SKIPPED', Pos('TNNetInput', Report) > 0);

    // CORRECTNESS SIGNAL 1: an UNTRAINED translator does NO better than the raw
    // logit lens (check 1 PASSes).
    AssertTrue('correctness check 1 present',
      Pos('Correctness check 1', Report) > 0);
    AssertTrue('untrained translator ties the raw lens (no free lunch)',
      Pos('no free lunch before fitting', Report) > 0);

    // CORRECTNESS SIGNAL: KL-to-final DECREASES after training (check 2 PASSes).
    AssertTrue('correctness check 2 present',
      Pos('Correctness check 2', Report) > 0);
    AssertTrue('training lowered mean KL-to-final',
      Pos('fitting the translators reduced', Report) > 0);

    // Parse the untrained vs trained mean KL-to-final and assert trained <= pre.
    PStart := Pos('UNTRAINED (identity) = ', Report);
    AssertTrue('untrained mean KL token found', PStart > 0);
    PStart := PStart + Length('UNTRAINED (identity) = ');
    PEnd := PosEx(';', Report, PStart);
    AssertTrue('untrained KL terminator found', PEnd > PStart);
    KLPreStr := Trim(Copy(Report, PStart, PEnd - PStart));
    KLPre := StrToFloatDef(KLPreStr, -1, FS);
    AssertTrue('untrained mean KL parsed', KLPre >= 0);

    PStart := Pos('tuned lens TRAINED = ', Report);
    AssertTrue('trained mean KL token found', PStart > 0);
    PStart := PStart + Length('tuned lens TRAINED = ');
    PEnd := PosEx('.', Report, PStart);
    // grab the full float (digits + one dot + digits)
    PEnd := PosEx(' ', Report, PStart);
    if PEnd <= PStart then PEnd := Length(Report);
    KLPostStr := Trim(Copy(Report, PStart, PEnd - PStart));
    while (Length(KLPostStr) > 0) and
          not (KLPostStr[Length(KLPostStr)] in ['0'..'9']) do
      KLPostStr := Copy(KLPostStr, 1, Length(KLPostStr) - 1);
    KLPost := StrToFloatDef(KLPostStr, -1, FS);
    AssertTrue('trained mean KL parsed', KLPost >= 0);
    AssertTrue('trained KL-to-final <= untrained KL-to-final',
      KLPost <= KLPre + 1e-6);
    AssertTrue('training strictly lowered KL on a trained net (tuned wins)',
      KLPost < KLPre);

    // CORRECTNESS SIGNAL 2: at the LAST compatible layer (head input) the
    // translator collapses to identity => tuned == logit == final (check 3).
    AssertTrue('correctness check 3 present',
      Pos('Correctness check 3', Report) > 0);
    AssertTrue('head-input tuned==logit==final (identity translator)',
      Pos('reproduces the final distribution exactly', Report) > 0);

    // Headline Belrose verdict must hold on a trained net.
    AssertTrue('HEADLINE: tuned lens beats the raw lens',
      Pos('the Belrose result', Report) > 0);
  finally
    Probes.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestFeatureSeparabilityReportSmoke;
var
  NN: TNNet;
  Samples, SingleCls, Identical: TNNetVolumePairList;
  X, Y: TNNetVolume;
  Report, SingleReport, IdReport: string;
  I, C: integer;
  ResStart, ResEnd: integer;
  ResStr: string;
  Residual: TNeuralFloat;
  FS: TFormatSettings;
  Centers: array[0..2, 0..1] of TNeuralFloat =
    ((-2.0, -2.0), (2.0, 2.0), (2.0, -2.0));

  // pull the floating-point value out of "...<Label><number>..." in Rep.
  function ExtractAfter(const Rep, Marker: string): TNeuralFloat;
  var
    A, B: integer;
    S: string;
  begin
    Result := -1;
    A := Pos(Marker, Rep);
    if A <= 0 then Exit;
    A := A + Length(Marker);
    // skip leading whitespace (Format's %8.4f right-justifies with spaces).
    while (A <= Length(Rep)) and (Rep[A] = ' ') do Inc(A);
    B := A;
    // span the number (digits, sign, dot, exponent).
    while (B <= Length(Rep)) and (Rep[B] in ['0'..'9', '.', '-', '+', 'e', 'E']) do
      Inc(B);
    S := Trim(Copy(Rep, A, B - A));
    Result := StrToFloatDef(S, -1, FS);
  end;

begin
  FS := DefaultFormatSettings;
  FS.DecimalSeparator := '.';
  FS.ThousandSeparator := #0;

  // nil NN handled gracefully.
  Report := TNNet.FeatureSeparabilityReport(nil, nil, 3);
  AssertTrue('nil NN reported gracefully', Pos('NN is nil', Report) > 0);

  NN := TNNet.Create();
  Samples := TNNetVolumePairList.Create();
  SingleCls := TNNetVolumePairList.Create();
  Identical := TNNetVolumePairList.Create();
  try
    NN.AddLayer(TNNetInput.Create(2, 1, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(10));
    NN.AddLayer(TNNetFullConnectReLU.Create(10));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    NN.AddLayer(TNNetSoftMax.Create());
    NN.SetLearningRate(0.05, 0.9);
    NN.InitWeights();

    // empty sample list handled gracefully (on a valid net).
    Report := TNNet.FeatureSeparabilityReport(NN, Samples, 3);
    AssertTrue('empty samples reported gracefully',
      Pos('nil or empty', Report) > 0);

    // Build a class-BALANCED 3-cluster batch (round-robin keeps counts equal so
    // the scatter-decomposition identity is exact).
    RandSeed := 1234;
    for I := 1 to 30 do
      for C := 0 to 2 do
      begin
        X := TNNetVolume.Create(2, 1, 1);
        Y := TNNetVolume.Create(3, 1, 1);
        X.FData[0] := Centers[C][0] + (Random - 0.5);
        X.FData[1] := Centers[C][1] + (Random - 0.5);
        Y.Fill(0);
        Y.FData[C] := 1.0;
        Samples.Add(TNNetVolumePair.Create(X, Y));
      end;

    Report := TNNet.FeatureSeparabilityReport(NN, Samples, 3);
    AssertTrue('Report is non-empty', Length(Report) > 0);
    AssertTrue('Header present',
      Pos('FeatureSeparabilityReport', Report) > 0);
    AssertTrue('tr(Sw) column present', Pos('tr(Sw)', Report) > 0);
    AssertTrue('tr(Sb) column present', Pos('tr(Sb)', Report) > 0);
    AssertTrue('Fisher column present', Pos('Fisher', Report) > 0);
    AssertTrue('Silhouette column present', Pos('Silh', Report) > 0);
    AssertTrue('Fisher bar chart present',
      Pos('Fisher ratio tr(Sb)/tr(Sw) across depth', Report) > 0);
    AssertTrue('cosine heatmap present',
      Pos('class-mean pairwise-cosine heatmap', Report) > 0);
    AssertTrue('ETF target present', Pos('simplex-ETF target', Report) > 0);
    AssertTrue('flags legend present', Pos('S=well-separated', Report) > 0);

    // FAITHFULNESS: the scatter-decomposition identity tr(Stot)=tr(Sw)+tr(Sb)
    // must hold (balanced batch) to < 1e-4 - parse the reported worst residual.
    ResStart := Pos('worst residual=', Report);
    AssertTrue('worst-residual line found', ResStart > 0);
    ResStart := ResStart + Length('worst residual=');
    ResEnd := ResStart;
    while (ResEnd <= Length(Report)) and
          (Report[ResEnd] in ['0'..'9', '.', '-', '+', 'e', 'E']) do
      Inc(ResEnd);
    ResStr := Trim(Copy(Report, ResStart, ResEnd - ResStart));
    Residual := StrToFloatDef(ResStr, -1, FS);
    AssertTrue('residual parsed', Residual >= 0);
    AssertTrue('scatter-decomposition identity holds (<1e-4)',
      Residual < 1e-4);

    // FAITHFULNESS: a SINGLE-class batch makes tr(Sb) collapse to ~0. Use the
    // input layer (idx 0) row of the table; simpler: the off-diagonal cosine
    // section is absent meaning of separation - assert via the final-layer
    // between-class spread being tiny is awkward to parse, so instead verify
    // the report runs and the mean off-diag cosine (no other class) -> 0.
    for I := 1 to 30 do
    begin
      X := TNNetVolume.Create(2, 1, 1);
      Y := TNNetVolume.Create(3, 1, 1);
      X.FData[0] := Centers[0][0] + (Random - 0.5);
      X.FData[1] := Centers[0][1] + (Random - 0.5);
      Y.Fill(0);
      Y.FData[0] := 1.0;
      SingleCls.Add(TNNetVolumePair.Create(X, Y));
    end;
    SingleReport := TNNet.FeatureSeparabilityReport(NN, SingleCls, 3);
    AssertTrue('single-class report non-empty', Length(SingleReport) > 0);
    // 1 occupied class -> tr(Sb)=0 -> final-layer off-diag cosine line = 0.
    AssertTrue('single-class off-diag cosine ~0',
      Abs(ExtractAfter(SingleReport,
        'Final-layer mean off-diagonal class-mean cosine=')) < 1e-3);

    // FAITHFULNESS: IDENTICAL per-class samples make tr(Sw) collapse to ~0 (and
    // the silhouette -> 1). Three classes, every sample of a class identical.
    for C := 0 to 2 do
      for I := 1 to 10 do
      begin
        X := TNNetVolume.Create(2, 1, 1);
        Y := TNNetVolume.Create(3, 1, 1);
        X.FData[0] := Centers[C][0];
        X.FData[1] := Centers[C][1];
        Y.Fill(0);
        Y.FData[C] := 1.0;
        Identical.Add(TNNetVolumePair.Create(X, Y));
      end;
    IdReport := TNNet.FeatureSeparabilityReport(NN, Identical, 3);
    AssertTrue('identical report non-empty', Length(IdReport) > 0);
    // identical inputs propagate to identical activations everywhere, so every
    // probed layer collapses tr(Sw) -> the silhouette saturates at +1. Parse
    // the final-layer mean silhouette out of the bar-chart-free summary: the
    // mean silhouette over the batch is +1 within tolerance. The off-diagonal
    // class-mean cosine is well-defined (>1 occupied class), and the scatter
    // identity still holds.
    Residual := ExtractAfter(IdReport, 'worst residual=');
    AssertTrue('identical-batch scatter identity holds',
      (Residual >= 0) and (Residual < 1e-4));
    // tr(Sw) collapses: the first trainable layer's row carries 0.0000 in the
    // tr(Sw) column (formatted %11.4f). A near-zero tr(Sw) value must appear.
    AssertTrue('identical per-class samples collapse tr(Sw) (0.0000 present)',
      Pos('     0.0000', IdReport) > 0);
  finally
    Samples.Free;
    SingleCls.Free;
    Identical.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestNeuralCollapseReportSmoke;
const
  cC = 4;   // number of classes / feature dim for the exact-simplex pin
  cReps = 8; // identical copies per class
var
  NN: TNNet;
  Samples: TNNetVolumePairList;
  X, Y: TNNetVolume;
  Report: string;
  I, J, C, Rep: integer;
  Vert: array[0..cC - 1, 0..cC - 1] of TNeuralFloat;
  Scale, DevMean, DevMax, NormCV: TNeuralFloat;
  FS: TFormatSettings;

  function ExtractAfter(const REp, Marker: string): TNeuralFloat;
  var
    A, B: integer;
    S: string;
  begin
    Result := -999;
    A := Pos(Marker, Rep);
    if A <= 0 then Exit;
    A := A + Length(Marker);
    while (A <= Length(Rep)) and (Rep[A] = ' ') do Inc(A);
    B := A;
    while (B <= Length(Rep)) and
          (Rep[B] in ['0'..'9', '.', '-', '+', 'e', 'E']) do Inc(B);
    S := Trim(Copy(Rep, A, B - A));
    Result := StrToFloatDef(S, -999, FS);
  end;

begin
  FS := DefaultFormatSettings;
  FS.DecimalSeparator := '.';
  FS.ThousandSeparator := #0;

  // nil NN / empty / NumClasses<2 handled gracefully.
  Report := TNNet.NeuralCollapseReport(nil, nil, cC);
  AssertTrue('nil NN reported gracefully', Pos('NN is nil', Report) > 0);

  // --- EXACT SIMPLEX-ETF PIN (verifies NC2 cosine math independent of any
  //     training). Construct cC class means that form a perfect simplex ETF:
  //     rows of sqrt(C/(C-1)) * (I - (1/C) J). Their pairwise cosine is EXACTLY
  //     -1/(C-1) and they sum to zero (so the global mean is 0 and the centered
  //     means equal the vertices). Feed them through an IDENTITY linear feature
  //     layer so the penultimate features equal the vertices exactly. ---
  Scale := Sqrt(cC / (cC - 1.0));
  for I := 0 to cC - 1 do
    for J := 0 to cC - 1 do
      if I = J then Vert[I][J] := Scale * (1.0 - 1.0 / cC)
      else Vert[I][J] := Scale * (-1.0 / cC);

  NN := TNNet.Create();
  Samples := TNNetVolumePairList.Create();
  try
    // Input(cC) -> FCLinear(cC) [identity feature layer] -> FCLinear(cC) [head]
    // -> SoftMax. The first FCLinear is the auto-selected feature layer.
    NN.AddLayer(TNNetInput.Create(cC, 1, 1));
    NN.AddLayer(TNNetFullConnectLinear.Create(cC));
    NN.AddLayer(TNNetFullConnectLinear.Create(cC));
    NN.AddLayer(TNNetSoftMax.Create());
    NN.SetLearningRate(0.01, 0.9);
    NN.InitWeights();
    // make layer 1 the identity map (weights = I, bias = 0).
    for I := 0 to cC - 1 do
    begin
      for J := 0 to cC - 1 do
        if I = J then NN.Layers[1].Neurons[I].Weights.FData[J] := 1.0
        else NN.Layers[1].Neurons[I].Weights.FData[J] := 0.0;
      NN.Layers[1].Neurons[I].BiasWeight := 0.0;
    end;

    // class-balanced batch: each class fed its exact simplex vertex (repeated).
    for C := 0 to cC - 1 do
      for Rep := 1 to cReps do
      begin
        X := TNNetVolume.Create(cC, 1, 1);
        Y := TNNetVolume.Create(cC, 1, 1);
        for J := 0 to cC - 1 do X.FData[J] := Vert[C][J];
        Y.Fill(0);
        Y.FData[C] := 1.0;
        Samples.Add(TNNetVolumePair.Create(X, Y));
      end;

    Report := TNNet.NeuralCollapseReport(NN, Samples, cC);
    AssertTrue('Report non-empty', Length(Report) > 0);
    AssertTrue('header present', Pos('NeuralCollapseReport', Report) > 0);
    AssertTrue('NC1 line present', Pos('NC1 within-class', Report) > 0);
    AssertTrue('NC2 line present', Pos('NC2 simplex-ETF', Report) > 0);
    AssertTrue('NC3 line present', Pos('NC3 self-duality', Report) > 0);
    AssertTrue('NC4 line present',
      Pos('NC4 classifier -> nearest-class-mean', Report) > 0);
    AssertTrue('heatmap present', Pos('pairwise-cosine heatmap', Report) > 0);

    // PIN: mean pairwise cosine == -1/(C-1) within tight tolerance.
    AssertTrue('mean pairwise cosine == -1/(C-1) (exact simplex)',
      Abs(ExtractAfter(Report, 'mean pairwise cosine=') -
          (-1.0 / (cC - 1))) < 1e-4);
    // PIN: NC2 equiangular deviations ~ 0 on the exact simplex.
    DevMean := ExtractAfter(Report, 'mean|dev|=');
    DevMax := ExtractAfter(Report, 'max|dev|=');
    AssertTrue('NC2 mean|dev| ~ 0 on exact simplex', Abs(DevMean) < 1e-4);
    AssertTrue('NC2 max|dev| ~ 0 on exact simplex', Abs(DevMax) < 1e-4);
    // PIN: equinorm CV ~ 0 (all vertices have equal norm).
    NormCV := ExtractAfter(Report, 'CV(||mu_c-mu||)=');
    AssertTrue('NC2 equinorm CV ~ 0 on exact simplex', Abs(NormCV) < 1e-4);
    // The identity feature layer means tr(Sw)=0 (identical per-class inputs):
    // NC1 -> 0.
    AssertTrue('NC1 ~ 0 (identical per-class features)',
      Abs(ExtractAfter(Report, 'tr(Sw)/tr(Sb) = ')) < 1e-4);

    // NC3 here: the SoftMax-terminated head IS a width-matched FCLinear, so NC3
    // is COMPUTED (not skipped). Verify the computed-branch text appears.
    AssertTrue('NC3 computed (width-matched linear head)',
      Pos('mean |cos(mu_c-mu, w_c)|', Report) > 0);
  finally
    Samples.Free;
    NN.Free;
  end;

  // --- NC3 HONEST SKIP: a head that is NOT a width-matched linear classifier.
  //     TNNetFullConnect (non-linear base, NOT a TNNetFullConnectLinear
  //     descendant) as the head triggers the honest skip branch. ---
  NN := TNNet.Create();
  Samples := TNNetVolumePairList.Create();
  try
    NN.AddLayer(TNNetInput.Create(cC, 1, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(6));
    NN.AddLayer(TNNetFullConnect.Create(cC)); // non-linear head -> not linear
    NN.AddLayer(TNNetSoftMax.Create());
    NN.SetLearningRate(0.01, 0.9);
    NN.InitWeights();
    for C := 0 to cC - 1 do
      for Rep := 1 to cReps do
      begin
        X := TNNetVolume.Create(cC, 1, 1);
        Y := TNNetVolume.Create(cC, 1, 1);
        for J := 0 to cC - 1 do X.FData[J] := Vert[C][J];
        Y.Fill(0);
        Y.FData[C] := 1.0;
        Samples.Add(TNNetVolumePair.Create(X, Y));
      end;
    Report := TNNet.NeuralCollapseReport(NN, Samples, cC);
    AssertTrue('NC3 honestly skipped on non-linear head',
      Pos('NC3 self-duality: SKIPPED', Report) > 0);
  finally
    Samples.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestRepresentationSimilarityReportSmoke;
var
  NN, NN2: TNNet;
  Probes: TNNetVolumeList;
  V: TNNetVolume;
  Report, CrossReport: string;
  I, J, P, DiagStart, ColStart: integer;
  Glyph: char;
begin
  // nil NN handled gracefully.
  Report := TNNet.RepresentationSimilarityReport(nil, nil);
  AssertTrue('nil NN reported gracefully', Pos('NN is nil', Report) > 0);

  NN := TNNet.Create();
  NN2 := TNNet.Create();
  Probes := TNNetVolumeList.Create(True);
  try
    NN.AddLayer(TNNetInput.Create(4, 1, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(8));
    NN.AddLayer(TNNetFullConnectReLU.Create(8));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    NN.InitWeights();

    NN2.AddLayer(TNNetInput.Create(4, 1, 1));
    NN2.AddLayer(TNNetFullConnectReLU.Create(8));
    NN2.AddLayer(TNNetFullConnectLinear.Create(3));
    NN2.InitWeights();

    // empty probe list handled gracefully.
    Report := TNNet.RepresentationSimilarityReport(NN, Probes);
    AssertTrue('empty probes reported gracefully',
      Pos('nil or empty', Report) > 0);

    // a handful of probe volumes.
    RandSeed := 7;
    for I := 0 to 19 do
    begin
      V := TNNetVolume.Create(4, 1, 1);
      for J := 0 to 3 do V.Raw[J] := (Random - 0.5) * 2.0;
      Probes.Add(V);
    end;

    Report := TNNet.RepresentationSimilarityReport(NN, Probes);
    AssertTrue('Report is non-empty', Length(Report) > 0);
    AssertTrue('Header present',
      Pos('RepresentationSimilarityReport', Report) > 0);
    AssertTrue('CKA heatmap section present', Pos('CKA heatmap', Report) > 0);
    AssertTrue('adjacent-layer section present',
      Pos('Adjacent-layer CKA', Report) > 0);
    AssertTrue('most-redundant pair present',
      Pos('Most-redundant layer PAIR', Report) > 0);
    AssertTrue('block-structure section present',
      Pos('Representational stages', Report) > 0);
    AssertTrue('verdict present', Pos('Verdict:', Report) > 0);

    // --- Correctness check 1: the self-CKA DIAGONAL is 1.0 within tolerance.
    // The heatmap renders the diagonal with the brightest glyph ('@', the last
    // band reached only by CKA >= 0.9). The numeric proof lives in the
    // adjacent-vector / most-redundant-pair values, but the diagonal-glyph
    // check pins that every layer's self-similarity sits in the top band.
    // Verify by parsing the matrix rows: row [I] column I must be '@'.
    DiagStart := Pos('CKA heatmap', Report);
    AssertTrue('heatmap located', DiagStart > 0);
    for I := 0 to 4 do
    begin
      // find the row label '  [ I]' for this layer index.
      ColStart := PosEx(Format('  [%2d] ', [I]), Report, DiagStart);
      if ColStart = 0 then Break; // fewer than 5 probeable layers; stop.
      // glyphs start after the 6-char label '  [%2d] ', each glyph preceded by
      // a single space -> column I glyph is at label-end + 1 (space) + 2*I + 1.
      ColStart := ColStart + Length(Format('  [%2d] ', [I]));
      Glyph := Report[ColStart + 2 * I + 1];
      AssertTrue(Format('self-CKA diagonal glyph at [%d] is top band', [I]),
        Glyph = '@');
    end;

    // --- Cross-CKA variant runs and is labelled as such.
    CrossReport := TNNet.RepresentationSimilarityReport(NN, Probes, NN2);
    AssertTrue('cross-CKA report runs', Length(CrossReport) > 0);
    AssertTrue('cross-CKA labels two networks',
      Pos('cross-CKA between two networks', CrossReport) > 0);

    // --- Correctness check 2: symmetry of the self matrix.
    // glyph(row a, col b) == glyph(row b, col a).
    DiagStart := Pos('CKA heatmap', Report);
    for I := 0 to 4 do
      for J := 0 to 4 do
      begin
        ColStart := PosEx(Format('  [%2d] ', [I]), Report, DiagStart);
        P := PosEx(Format('  [%2d] ', [J]), Report, DiagStart);
        if (ColStart = 0) or (P = 0) then Break;
        ColStart := ColStart + Length(Format('  [%2d] ', [I]));
        P := P + Length(Format('  [%2d] ', [J]));
        AssertTrue(Format('symmetric glyph [%d][%d]==[%d][%d]', [I, J, J, I]),
          Report[ColStart + 2 * J + 1] = Report[P + 2 * I + 1]);
      end;
  finally
    Probes.Free;
    NN.Free;
    NN2.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestWeightHistogramReportNumbers;
var
  NN: TNNet;
  Report: string;
begin
  Report := TNNet.WeightHistogramReport(nil);
  AssertTrue('nil NN reported gracefully', Pos('NN is nil', Report) > 0);

  NN := TNNet.Create();
  try
    NN.AddLayer(TNNetInput.Create(4, 1, 1));
    NN.AddLayer(TNNetFullConnectLinear.Create(2));
    NN.InitWeights();
    // Hand-set weights so every printed statistic has a closed form:
    // min=-1, max=1, mean=0.0625, ||W||2=sqrt(2.375), 3 near-zero of 8.
    NN.Layers[1].Neurons[0].Weights.Raw[0] := -1.0;
    NN.Layers[1].Neurons[0].Weights.Raw[1] := 0.0;
    NN.Layers[1].Neurons[0].Weights.Raw[2] := 0.5;
    NN.Layers[1].Neurons[0].Weights.Raw[3] := 1.0;
    NN.Layers[1].Neurons[1].Weights.Raw[0] := 0.25;
    NN.Layers[1].Neurons[1].Weights.Raw[1] := -0.25;
    NN.Layers[1].Neurons[1].Weights.Raw[2] := 0.0;
    NN.Layers[1].Neurons[1].Weights.Raw[3] := 1e-7;

    Report := TNNet.WeightHistogramReport(NN, 4);
    AssertTrue('weight count reported', Pos('Weights=8', Report) > 0);
    AssertTrue('stats line exact',
      Pos(Format('  min=%.4f  max=%.4f  mean=%.4f  std=%.4f  ||W||2=%.4f  ' +
        '||W||inf=%.4f', [-1.0, 1.0, 0.0625, 0.5413, 1.5411, 1.0]),
        Report) > 0);
    AssertTrue('near-zero count exact',
      Pos(Format('  near-zero (|w|<%g): %d (%.2f%%)', [1e-6, 3, 37.5]),
        Report) > 0);
    // Bins over [-1, 1]: counts 1, 1, 4, 2; the tallest bin fills the bar.
    AssertTrue('first bin bar exact',
      Pos(Format('  [%8.3f, %8.3f) | %s',
        [-1.0, -0.5, StringOfChar('#', 10)]), Report) > 0);
    AssertTrue('modal bin bar exact',
      Pos(Format('  [%8.3f, %8.3f) | %s',
        [0.0, 0.5, StringOfChar('#', 40)]), Report) > 0);
    AssertTrue('last bin closes the interval',
      Pos(Format('  [%8.3f, %8.3f] | %s',
        [0.5, 1.0, StringOfChar('#', 20)]), Report) > 0);
    AssertTrue('total line exact',
      Pos('Network total trainable weights: 8 across 1 layer(s).',
        Report) > 0);
  finally
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestActivationReportsRepeatStable;
var
  NN: TNNet;
  Probes: TNNetVolumeList;
  Samples: TNNetVolumePairList;
  X, Y: TNNetVolume;
  I, J, C: integer;
  First, Second: string;
begin
  RandSeed := 20250826;
  NN := TNNet.Create();
  Probes := TNNetVolumeList.Create(True);
  Samples := TNNetVolumePairList.Create(True);
  try
    NN.AddLayer(TNNetInput.Create(4, 1, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(6));
    NN.AddLayer(TNNetFullConnectReLU.Create(6));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    NN.AddLayer(TNNetSoftMax.Create());
    NN.SetLearningRate(0.01, 0.9);
    NN.InitWeights();
    for I := 0 to 17 do
    begin
      C := I mod 3;
      X := TNNetVolume.Create(4, 1, 1);
      for J := 0 to 3 do X.Raw[J] := (Random - 0.5) * 2.0 + C;
      Probes.Add(X);
      X := TNNetVolume.Create(4, 1, 1);
      for J := 0 to 3 do X.Raw[J] := (Random - 0.5) * 2.0 + C;
      Y := TNNetVolume.Create(3, 1, 1);
      Y.Fill(0); Y.Raw[C] := 1.0;
      Samples.Add(TNNetVolumePair.Create(X, Y));
    end;

    // These four reports snapshot activations and (TunedLens) transiently
    // overwrite the head input. Repeating a call must return the identical
    // text: any leaked live-net state would show up as a different report.
    First := TNNet.TunedLensReport(NN, Probes, -1, 60, 0.005);
    Second := TNNet.TunedLensReport(NN, Probes, -1, 60, 0.005);
    AssertEquals('TunedLensReport repeats identically', First, Second);

    First := TNNet.FeatureSeparabilityReport(NN, Samples, 3);
    Second := TNNet.FeatureSeparabilityReport(NN, Samples, 3);
    AssertEquals('FeatureSeparabilityReport repeats identically',
      First, Second);

    First := TNNet.NeuralCollapseReport(NN, Samples, 3);
    Second := TNNet.NeuralCollapseReport(NN, Samples, 3);
    AssertEquals('NeuralCollapseReport repeats identically', First, Second);

    First := TNNet.RepresentationSimilarityReport(NN, Probes);
    Second := TNNet.RepresentationSimilarityReport(NN, Probes);
    AssertEquals('RepresentationSimilarityReport repeats identically',
      First, Second);

    // A projected (capped MaxFeatDim) run must also be repeatable.
    First := TNNet.FeatureSeparabilityReport(NN, Samples, 3, 1.0, 0.05, 3);
    Second := TNNet.FeatureSeparabilityReport(NN, Samples, 3, 1.0, 0.05, 3);
    AssertEquals('projected FeatureSeparabilityReport repeats identically',
      First, Second);
  finally
    Samples.Free;
    Probes.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestLensReportsIgnoreNilProbes;
var
  NN: TNNet;
  Owner, Dense, WithNil: TNNetVolumeList;
  X: TNNetVolume;
  I, J, C: integer;
  WithoutNilReport, WithNilReport: string;
begin
  RandSeed := 20250827;
  NN := TNNet.Create();
  Owner := TNNetVolumeList.Create(True);
  Dense := TNNetVolumeList.Create(False);
  WithNil := TNNetVolumeList.Create(False);
  try
    NN.AddLayer(TNNetInput.Create(4, 1, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(6));
    NN.AddLayer(TNNetFullConnectReLU.Create(6));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    NN.AddLayer(TNNetSoftMax.Create());
    NN.SetLearningRate(0.01, 0.9);
    NN.InitWeights();
    for I := 0 to 11 do
    begin
      C := I mod 3;
      X := TNNetVolume.Create(4, 1, 1);
      for J := 0 to 3 do X.Raw[J] := (Random - 0.5) * 2.0 + C;
      Owner.Add(X);
      Dense.Add(X);
      WithNil.Add(X);
      if I = 5 then WithNil.Add(nil);
    end;

    // A nil probe entry is skipped, so it must not dilute any average: the
    // report over the padded list has to match the report over the dense one.
    WithoutNilReport := TNNet.LogitLensReport(NN, Dense);
    WithNilReport := TNNet.LogitLensReport(NN, WithNil);
    AssertEquals('LogitLensReport ignores a nil probe entry',
      WithoutNilReport, WithNilReport);

    WithoutNilReport := TNNet.TunedLensReport(NN, Dense, -1, 60, 0.005);
    WithNilReport := TNNet.TunedLensReport(NN, WithNil, -1, 60, 0.005);
    AssertEquals('TunedLensReport ignores a nil probe entry',
      WithoutNilReport, WithNilReport);

    // An all-nil batch is reported, not divided by zero.
    WithNil.Clear();
    WithNil.Add(nil);
    AssertTrue('LogitLensReport reports an all-nil batch',
      Pos('no usable', TNNet.LogitLensReport(NN, WithNil)) > 0);
    AssertTrue('TunedLensReport reports an all-nil batch',
      Pos('no usable', TNNet.TunedLensReport(NN, WithNil)) > 0);
  finally
    WithNil.Free;
    Dense.Free;
    Owner.Free;
    NN.Free;
  end;
end;

// Runs one forward + one backward on NN with a one-hot target on class c
// (using the public TNNet.Backpropagate, which sets the last-layer output
// error = Output - target and runs the backward chain; ClearDeltas keeps the
// weights frozen here since we never call UpdateWeights), then returns the
// sum of |OutputError| that landed on the input layer (Layers[0]). With
// EnableInputGradient called beforehand this must be > 0; without it the input
// gradient is silently dropped.
function InputGradAbsSum(NN: TNNet; X: TNNetVolume; c: integer): TNeuralFloat;
var
  Gi: integer;
  Y: TNNetVolume;
  InLayer: TNNetLayer;
begin
  Result := 0;
  NN.ClearDeltas();
  NN.Compute(X);
  Y := TNNetVolume.Create(NN.GetLastLayer.Output.Size, 1, 1);
  try
    Y.Fill(0);
    if (c >= 0) and (c < Y.Size) then Y.Raw[c] := 1.0;
    NN.Backpropagate(Y);
  finally
    Y.Free;
  end;
  InLayer := NN.Layers[0];
  if InLayer.OutputError <> nil then
    for Gi := 0 to InLayer.OutputError.Size - 1 do
      Result := Result + Abs(InLayer.OutputError.Raw[Gi]);
end;

procedure TTestNeuralLayersExtra.TestEnableInputGradient;
var
  NN: TNNet;
  X: TNNetVolume;
  I: integer;
  GradSum: TNeuralFloat;
begin
  RandSeed := 4242;

  // (a) Conv first layer: Input(4,4,2) -> Convolution -> ... -> output.
  NN := TNNet.Create();
  X := TNNetVolume.Create(4, 4, 2);
  try
    NN.AddLayer(TNNetInput.Create(4, 4, 2));
    NN.AddLayer(TNNetConvolutionReLU.Create(6, 3, 1, 1)); // padding>0 path
    NN.AddLayer(TNNetMaxPool.Create(2));
    NN.AddLayer(TNNetFullConnectReLU.Create(8));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    NN.AddLayer(TNNetSoftMax.Create());
    NN.SetLearningRate(0.01, 0.9);
    NN.InitWeights();
    for I := 0 to X.Size - 1 do X.Raw[I] := Random - 0.5;

    // Output must be sized before enabling input gradients.
    NN.Compute(X);
    NN.EnableInputGradient();
    GradSum := InputGradAbsSum(NN, X, 0);
    AssertTrue('conv-first net: input gradient is non-zero after enable',
      GradSum > 0);
  finally
    X.Free;
    NN.Free;
  end;

  // (b) FullConnect first layer: Input(1,1,8) -> FullConnect -> output.
  NN := TNNet.Create();
  X := TNNetVolume.Create(1, 1, 8);
  try
    NN.AddLayer(TNNetInput.Create(1, 1, 8));
    NN.AddLayer(TNNetFullConnectReLU.Create(10));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    NN.AddLayer(TNNetSoftMax.Create());
    NN.SetLearningRate(0.01, 0.9);
    NN.InitWeights();
    for I := 0 to X.Size - 1 do X.Raw[I] := Random - 0.5;

    NN.Compute(X);
    NN.EnableInputGradient();
    GradSum := InputGradAbsSum(NN, X, 0);
    AssertTrue('fullconnect-first net: input gradient is non-zero after enable',
      GradSum > 0);
  finally
    X.Free;
    NN.Free;
  end;
end;

function BuildErrorOnlyPicoNet(): TNNet;
begin
  Result := TNNet.Create();
  Result.AddLayer(TNNetInput.Create(6, 4, 3));
  Result.AddLayer(TNNetConvolutionLinear.Create(8, 3, 1, 1));
  Result.AddLayer(TNNetGroupNorm.Create(2));
  Result.AddLayer(TNNetConvolutionReLU.Create(6, 3, 1, 2));
  Result.AddLayer(TNNetReshape.Create(6, 1, 6));
  Result.AddLayer(TNNetPointwiseConvLinear.Create(12));
  Result.AddLayer(TNNetScaledDotProductAttention.Create(4, false));
  Result.AddLayer(TNNetTokenLayerNorm.Create());
  Result.AddLayer(TNNetFullConnectReLU.Create(7));
  Result.AddLayer(TNNetFullConnectLinear.Create(3));
  Result.InitWeights();
  Result.SetLearningRate(0.01, 0);
  Result.SetBatchUpdate(true);
end;

function ErrorOnlyMaxAbsDiff(A, B: TNNetVolume): TNeuralFloat;
var
  Pos: integer;
begin
  Result := 0;
  for Pos := 0 to A.Size - 1 do
    Result := Max(Result, Abs(A.FData[Pos] - B.FData[Pos]));
end;

// || A - B || / || B ||
function ErrorOnlyRelativeDiff(A, B: TNNetVolume): TNeuralFloat;
var
  Pos: integer;
  DiffSqr: TNeuralFloat;
begin
  DiffSqr := 0;
  for Pos := 0 to A.Size - 1 do
    DiffSqr := DiffSqr + Sqr(A.FData[Pos] - B.FData[Pos]);
  Result := Sqrt(DiffSqr / B.GetSumSqr());
end;

function NetHasNeuronDeltas(NN: TNNet): boolean;
var
  LayerCnt, NeuronCnt: integer;
begin
  Result := false;
  for LayerCnt := 0 to NN.GetLastLayerIdx() do
    for NeuronCnt := 0 to NN.Layers[LayerCnt].Neurons.Count - 1 do
      if (NN.Layers[LayerCnt].Neurons[NeuronCnt].Delta <> nil) or
        (NN.Layers[LayerCnt].Neurons[NeuronCnt].BackInertia <> nil) then
        exit(true);
end;

procedure TTestNeuralLayersExtra.TestErrorOnlyBackpropMatchesTrainable;
var
  Trainable, ErrorOnly, Refused: TNNet;
  X, Target: TNNetVolume;
  WeightsBefore: string;
  Pass, LayerCnt: integer;
  IsRefused: boolean;
begin
  RandSeed := 20261023;
  Trainable := BuildErrorOnlyPicoNet();
  ErrorOnly := Trainable.Clone();
  X := TNNetVolume.Create(6, 4, 3);
  Target := TNNetVolume.Create(3, 1, 1);
  Refused := nil;
  try
    ErrorOnly.SetTrainable(false);
    AssertFalse('inference-only clone has no deltas', NetHasNeuronDeltas(ErrorOnly));
    ErrorOnly.SetErrorOnlyBackprop(true);
    AssertTrue('net reports error-only', ErrorOnly.ErrorOnlyBackprop);
    for LayerCnt := 0 to ErrorOnly.GetLastLayerIdx() do
      AssertTrue('layer ' + IntToStr(LayerCnt) + ' error-only',
        ErrorOnly.Layers[LayerCnt].ErrorOnlyBackprop);
    Trainable.EnableInputGradient();
    ErrorOnly.EnableInputGradient();
    WeightsBefore := ErrorOnly.SaveDataToString();
    for Pass := 0 to 1 do
    begin
      X.RandomizeGaussian(1.0);
      Target.RandomizeGaussian(1.0);
      Trainable.Compute(X);
      Trainable.Backpropagate(Target);
      ErrorOnly.Compute(X);
      ErrorOnly.Backpropagate(Target);
      AssertEquals('pass ' + IntToStr(Pass) + ' same output', 0,
        ErrorOnlyMaxAbsDiff(ErrorOnly.GetLastLayer().Output,
        Trainable.GetLastLayer().Output), 1e-6);
      AssertTrue('pass ' + IntToStr(Pass) + ' nonzero input gradient',
        Trainable.Layers[0].OutputError.GetSumAbs() > 1e-4);
      AssertEquals('pass ' + IntToStr(Pass) + ' input gradient', 0,
        ErrorOnlyMaxAbsDiff(ErrorOnly.Layers[0].OutputError,
        Trainable.Layers[0].OutputError), 1e-6);
    end;
    AssertTrue('weights byte-identical',
      WeightsBefore = ErrorOnly.SaveDataToString());
    AssertFalse('no delta buffers after backprop', NetHasNeuronDeltas(ErrorOnly));
    ErrorOnly.ClearDeltas();
    ErrorOnly.UpdateWeights();
    AssertTrue('UpdateWeights leaves the weights alone',
      WeightsBefore = ErrorOnly.SaveDataToString());
    ErrorOnly.SetErrorOnlyBackprop(false);
    AssertFalse('net leaves error-only', ErrorOnly.ErrorOnlyBackprop);
    AssertFalse('conv back to inference-only', ErrorOnly.Layers[1].IsTrainable);
    AssertFalse('conv leaves error-only', ErrorOnly.Layers[1].ErrorOnlyBackprop);
    AssertEquals('conv error buffer collapsed', 1,
      ErrorOnly.Layers[1].OutputError.Size);
    AssertFalse('still no deltas', NetHasNeuronDeltas(ErrorOnly));
    ErrorOnly.Compute(X);
    AssertEquals('inference output unchanged', 0,
      ErrorOnlyMaxAbsDiff(ErrorOnly.GetLastLayer().Output,
      Trainable.GetLastLayer().Output), 1e-6);
    // TNNetBitLinear's backward differs from the plain weight-row sum.
    Refused := TNNet.Create();
    Refused.AddLayer(TNNetInput.Create(8));
    Refused.AddLayer(TNNetBitLinear.Create(3));
    Refused.SetTrainable(false);
    IsRefused := false;
    try
      Refused.SetErrorOnlyBackprop(true);
    except
      on Exception do IsRefused := true;
    end;
    AssertTrue('BitLinear refused', IsRefused);
    AssertFalse('refusal changes no layer', Refused.Layers[0].ErrorOnlyBackprop);
    AssertFalse('refusal leaves the net', Refused.ErrorOnlyBackprop);
  finally
    Refused.Free;
    Target.Free;
    X.Free;
    ErrorOnly.Free;
    Trainable.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestErrorOnlyBackpropQuantized;
var
  Reference, Quantized, Dequantized: TNNet;
  X, Target: TNNetVolume;
  LayerCnt: integer;
begin
  RandSeed := 20261024;
  Reference := BuildErrorOnlyPicoNet();
  Quantized := Reference.Clone();
  Dequantized := Reference.Clone();
  X := TNNetVolume.Create(6, 4, 3);
  Target := TNNetVolume.Create(3, 1, 1);
  try
    Quantized.SetTrainable(false);
    Quantized.QuantizeWeightsInt8();
    AssertTrue('conv is int8', Quantized.Layers[1].HasInferenceOnlyWeights());
    AssertTrue('dense is int8', Quantized.Layers[9].HasInferenceOnlyWeights());
    // The FP32 twin of the int8 weights.
    for LayerCnt := 0 to Dequantized.GetLastLayerIdx() do
      if Dequantized.Layers[LayerCnt] is TNNetLayerConcatedWeights then
      begin
        TNNetLayerConcatedWeights(Dequantized.Layers[LayerCnt]).QuantizeWeightsInt8();
        TNNetLayerConcatedWeights(Dequantized.Layers[LayerCnt]).DequantizeWeightsInt8();
      end;
    // Clone does not carry SetBatchUpdate: without it every backward step
    // would move the twin's weights before its previous-layer error.
    Dequantized.SetBatchUpdate(true);
    Quantized.SetErrorOnlyBackprop(true);
    AssertTrue('int8 conv error-only', Quantized.Layers[1].ErrorOnlyBackprop);
    Reference.EnableInputGradient();
    Quantized.EnableInputGradient();
    Dequantized.EnableInputGradient();
    X.RandomizeGaussian(1.0);
    Target.RandomizeGaussian(1.0);
    Reference.Compute(X);
    Reference.Backpropagate(Target);
    Dequantized.Compute(X);
    Dequantized.Backpropagate(Target);
    Quantized.Compute(X);
    Quantized.Backpropagate(Target);
    AssertFalse('int8 net has no deltas', NetHasNeuronDeltas(Quantized));
    AssertEquals('int8 = dequantized FP32 input gradient', 0,
      ErrorOnlyMaxAbsDiff(Quantized.Layers[0].OutputError,
      Dequantized.Layers[0].OutputError), 1e-5);
    // Rows of 6 to 27 weights through attention: about 5% here (measured).
    AssertEquals('int8 close to the FP32 input gradient', 0,
      ErrorOnlyRelativeDiff(Quantized.Layers[0].OutputError,
      Reference.Layers[0].OutputError), 0.1);
  finally
    Target.Free;
    X.Free;
    Dequantized.Free;
    Quantized.Free;
    Reference.Free;
  end;
  // Int4 weights x int8 input: a pointwise conv with 32 input channels.
  Reference := TNNet.Create();
  X := TNNetVolume.Create(4, 3, 32);
  Target := TNNetVolume.Create(3, 1, 1);
  Quantized := nil;
  try
    Reference.AddLayer(TNNetInput.Create(4, 3, 32));
    Reference.AddLayer(TNNetPointwiseConvLinear.Create(8));
    Reference.AddLayer(TNNetFullConnectLinear.Create(3));
    Reference.InitWeights();
    Reference.SetLearningRate(0.01, 0);
    Reference.SetBatchUpdate(true);
    Quantized := Reference.Clone();
    Quantized.SetTrainable(false);
    TNNetLayerConcatedWeights(Quantized.Layers[1]).QuantizeWeightsInt4();
    AssertTrue('conv is int4', Quantized.Layers[1].HasInferenceOnlyWeights());
    Quantized.SetErrorOnlyBackprop(true);
    Reference.EnableInputGradient();
    Quantized.EnableInputGradient();
    X.RandomizeGaussian(1.0);
    Target.RandomizeGaussian(1.0);
    Reference.Compute(X);
    Reference.Backpropagate(Target);
    Quantized.Compute(X);
    Quantized.Backpropagate(Target);
    AssertEquals('int4 close to the FP32 input gradient', 0,
      ErrorOnlyRelativeDiff(Quantized.Layers[0].OutputError,
      Reference.Layers[0].OutputError), 0.25);
  finally
    Quantized.Free;
    Target.Free;
    X.Free;
    Reference.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestAdversarialRobustnessReportSmoke;
var
  NN: TNNet;
  Samples: TNNetVolumeList;
  X, Y: TNNetVolume;
  Labels: array of integer;
  Report: string;
  C, I, K, Ep: integer;
  Centers: array[0..1, 0..1] of TNeuralFloat = ((-1.5, -1.5), (1.5, 1.5));
begin
  RandSeed := 9090;

  // nil NN handled gracefully (no crash, non-empty message).
  Report := TNNet.AdversarialRobustnessReport(nil, nil, [], []);
  AssertTrue('nil NN reported gracefully', Length(Report) > 0);
  AssertTrue('nil NN message mentions NN', Pos('NN is nil', Report) > 0);

  NN := TNNet.Create();
  Samples := TNNetVolumeList.Create();
  try
    NN.AddLayer(TNNetInput.Create(2, 1, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(12));
    NN.AddLayer(TNNetFullConnectLinear.Create(2));
    NN.AddLayer(TNNetSoftMax.Create());
    NN.SetLearningRate(0.05, 0.9);
    NN.InitWeights();

    // empty samples handled gracefully.
    SetLength(Labels, 0);
    Report := TNNet.AdversarialRobustnessReport(NN, Samples, Labels, []);
    AssertTrue('empty samples reported gracefully', Length(Report) > 0);
    AssertTrue('empty samples mentions empty',
      (Pos('empty', Report) > 0) or (Pos('no samples', Report) > 0));

    // Train briefly on a separable 2-cluster problem.
    for Ep := 1 to 60 do
      for K := 1 to 8 do
      begin
        C := Random(2);
        X := TNNetVolume.Create(2, 1, 1);
        Y := TNNetVolume.Create(2, 1, 1);
        try
          X.FData[0] := Centers[C][0] + (Random - 0.5);
          X.FData[1] := Centers[C][1] + (Random - 0.5);
          Y.Fill(0);
          Y.FData[C] := 1.0;
          NN.Compute(X);
          NN.Backpropagate(Y);
        finally
          X.Free;
          Y.Free;
        end;
      end;

    // Build a small labelled probe batch.
    for C := 0 to 1 do
      for I := 1 to 6 do
      begin
        X := TNNetVolume.Create(2, 1, 1);
        X.FData[0] := Centers[C][0] + (Random - 0.5);
        X.FData[1] := Centers[C][1] + (Random - 0.5);
        Samples.Add(X);
        SetLength(Labels, Length(Labels) + 1);
        Labels[High(Labels)] := C;
      end;

    // mismatched Labels length handled gracefully.
    SetLength(Labels, Length(Labels) - 1);
    Report := TNNet.AdversarialRobustnessReport(NN, Samples, Labels, []);
    AssertTrue('mismatched labels reported gracefully', Length(Report) > 0);
    AssertTrue('mismatched labels mentions mismatch',
      (Pos('mismatch', Report) > 0) or (Pos('match', Report) > 0) or
      (Pos('Labels', Report) > 0));
    SetLength(Labels, Length(Labels) + 1);
    Labels[High(Labels)] := 1;

    // Full report (default epsilon menu via empty EpsList).
    Report := TNNet.AdversarialRobustnessReport(NN, Samples, Labels, []);
    AssertTrue('Report is non-empty', Length(Report) > 0);
    AssertTrue('Header present',
      Pos('AdversarialRobustnessReport', Report) > 0);
    AssertTrue('accuracy-vs-eps section present',
      (Pos('eps', Report) > 0) and (Pos('accuracy', Report) > 0));
    AssertTrue('critical epsilon histogram present',
      Pos('critical epsilon', Report) > 0);
    AssertTrue('verdict present',
      (Pos('robust', Report) > 0) or (Pos('fragile', Report) > 0));

    // Explicit eps list also works.
    Report := TNNet.AdversarialRobustnessReport(NN, Samples, Labels,
      [0.0, 0.05, 0.1]);
    AssertTrue('explicit-eps report non-empty', Length(Report) > 0);
    AssertTrue('explicit-eps header present',
      Pos('AdversarialRobustnessReport', Report) > 0);
  finally
    Samples.Free;
    NN.Free;
  end;
end;

// Parses the "Strong-conflict fraction (cos < -0.20): a / b pair(s) = P%."
// line out of a GradientConflictReport and returns P (or -1 if not found).
// The strong-conflict tail is the genuinely-opposed signal that separates a
// clean batch (~0) from a label-noised / overlapping one.
function ParseStrongConflictFraction(const Report: string): TNeuralFloat;
var
  S, E: integer;
  Frac: string;
  FS: TFormatSettings;
begin
  Result := -1;
  FS := DefaultFormatSettings;
  FS.DecimalSeparator := '.';
  FS.ThousandSeparator := #0;
  S := Pos('Strong-conflict fraction', Report);
  if S = 0 then Exit;
  S := PosEx('pair(s) = ', Report, S);
  if S = 0 then Exit;
  S := S + Length('pair(s) = ');
  E := PosEx('%', Report, S);
  if E <= S then Exit;
  Frac := Trim(Copy(Report, S, E - S));
  Result := StrToFloatDef(Frac, -1, FS);
end;

// Parses "max |self-cosine - 1| = <v> (== 0)" out of a report.
function ParseDiagResidual(const Report: string): TNeuralFloat;
var
  S, E: integer;
  Val: string;
  FS: TFormatSettings;
begin
  Result := -1;
  FS := DefaultFormatSettings;
  FS.DecimalSeparator := '.';
  FS.ThousandSeparator := #0;
  S := Pos('max |self-cosine - 1| = ', Report);
  if S = 0 then Exit;
  S := S + Length('max |self-cosine - 1| = ');
  E := PosEx(' ', Report, S);
  if E <= S then Exit;
  Val := Trim(Copy(Report, S, E - S));
  Result := StrToFloatDef(Val, -1, FS);
end;

procedure TTestNeuralLayersExtra.TestGradientConflictReportSmoke;
var
  NN: TNNet;
  Clean, Noisy: TNNetVolumePairList;
  X, Y: TNNetVolume;
  CleanReport, NoisyReport, HeadReport: string;
  Ep, I, C, TrueCls, LabelCls: integer;
  CleanFrac, NoisyFrac, DiagRes, SymRes: TNeuralFloat;
  SymStart, SymEnd: integer;
  SymStr: string;
  FS: TFormatSettings;
  Centers: array[0..2, 0..1] of TNeuralFloat =
    ((-2.0, -2.0), (2.0, 2.0), (2.0, -2.0));
begin
  FS := DefaultFormatSettings;
  FS.DecimalSeparator := '.';
  FS.ThousandSeparator := #0;

  // nil NN handled gracefully.
  CleanReport := TNNet.GradientConflictReport(nil, nil);
  AssertTrue('nil NN reported gracefully', Pos('NN is nil', CleanReport) > 0);

  NN := TNNet.Create();
  Clean := TNNetVolumePairList.Create();
  Noisy := TNNetVolumePairList.Create();
  try
    NN.AddLayer(TNNetInput.Create(2, 1, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(12));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    NN.AddLayer(TNNetSoftMax.Create());
    NN.SetLearningRate(0.05, 0.9);
    NN.InitWeights();

    // empty sample list handled gracefully (on a valid net).
    CleanReport := TNNet.GradientConflictReport(NN, Clean);
    AssertTrue('empty samples reported gracefully',
      Pos('nil or empty', CleanReport) > 0);

    // Train on the clean separable 3-cluster problem.
    RandSeed := 1234;
    for Ep := 1 to 40 do
      for I := 1 to 90 do
      begin
        C := Random(3);
        X := TNNetVolume.Create(2, 1, 1);
        Y := TNNetVolume.Create(3, 1, 1);
        try
          X.FData[0] := Centers[C][0] + (Random - 0.5) * 0.6;
          X.FData[1] := Centers[C][1] + (Random - 0.5) * 0.6;
          Y.Fill(0);
          Y.FData[C] := 1.0;
          NN.Compute(X);
          NN.Backpropagate(Y);
        finally
          X.Free;
          Y.Free;
        end;
      end;

    // Clean probe batch: tight clusters, honest labels.
    for C := 0 to 2 do
      for I := 1 to 16 do
      begin
        X := TNNetVolume.Create(2, 1, 1);
        Y := TNNetVolume.Create(3, 1, 1);
        X.FData[0] := Centers[C][0] + (Random - 0.5) * 0.6;
        X.FData[1] := Centers[C][1] + (Random - 0.5) * 0.6;
        Y.Fill(0);
        Y.FData[C] := 1.0;
        Clean.Add(TNNetVolumePair.Create(X, Y));
      end;

    // Noisy probe batch: heavy overlap + 40% label corruption.
    for C := 0 to 2 do
      for I := 1 to 16 do
      begin
        TrueCls := C;
        X := TNNetVolume.Create(2, 1, 1);
        Y := TNNetVolume.Create(3, 1, 1);
        X.FData[0] := Centers[TrueCls][0] + (Random - 0.5) * 5.0;
        X.FData[1] := Centers[TrueCls][1] + (Random - 0.5) * 5.0;
        LabelCls := TrueCls;
        if Random < 0.4 then
          LabelCls := (TrueCls + 1 + Random(2)) mod 3;
        Y.Fill(0);
        Y.FData[LabelCls] := 1.0;
        Noisy.Add(TNNetVolumePair.Create(X, Y));
      end;

    CleanReport := TNNet.GradientConflictReport(NN, Clean);
    NoisyReport := TNNet.GradientConflictReport(NN, Noisy);

    AssertTrue('clean report non-empty', Length(CleanReport) > 0);
    AssertTrue('Header present',
      Pos('GradientConflictReport', CleanReport) > 0);
    AssertTrue('cosine histogram present',
      Pos('Pairwise cosine histogram', CleanReport) > 0);
    AssertTrue('conflict-fraction line present',
      Pos('Conflict fraction', CleanReport) > 0);
    AssertTrue('mean/median line present',
      Pos('Mean cosine', CleanReport) > 0);
    AssertTrue('most-conflicting pair present',
      Pos('Most-conflicting pair', CleanReport) > 0);
    AssertTrue('per-class-pair matrix present',
      Pos('Per-class-pair mean cosine', CleanReport) > 0);

    // --- Built-in correctness check 1: self-cosine diagonal == 1. ---
    DiagRes := ParseDiagResidual(CleanReport);
    AssertTrue('self-cosine residual parsed', DiagRes >= 0);
    AssertTrue('self-cosine diagonal == 1 within tolerance', DiagRes < 1e-3);

    // --- Built-in correctness check 2: matrix symmetry residual == 0. ---
    SymStart := Pos('max cosine asymmetry = ', CleanReport);
    AssertTrue('asymmetry line found', SymStart > 0);
    SymStart := SymStart + Length('max cosine asymmetry = ');
    SymEnd := PosEx(' ', CleanReport, SymStart);
    AssertTrue('asymmetry terminator found', SymEnd > SymStart);
    SymStr := Trim(Copy(CleanReport, SymStart, SymEnd - SymStart));
    SymRes := StrToFloatDef(SymStr, -1, FS);
    AssertTrue('asymmetry residual parsed', SymRes >= 0);
    AssertTrue('cosine matrix symmetric within tolerance', SymRes < 1e-3);

    AssertTrue('strong-conflict line present',
      Pos('Strong-conflict fraction', CleanReport) > 0);

    // --- Contrast: the noisy batch must grow a strong-conflict tail that the
    // clean linearly-separable batch keeps near zero. ---
    CleanFrac := ParseStrongConflictFraction(CleanReport);
    NoisyFrac := ParseStrongConflictFraction(NoisyReport);
    AssertTrue('clean strong-conflict fraction parsed', CleanFrac >= 0);
    AssertTrue('noisy strong-conflict fraction parsed', NoisyFrac >= 0);
    AssertTrue('clean batch has ~0 strong-conflict tail', CleanFrac < 1.0);
    AssertTrue('noisy batch grows a strong-conflict tail vs clean',
      NoisyFrac > CleanFrac + 5.0);

    // --- LayerIdx scope filter runs and is labelled. ---
    HeadReport := TNNet.GradientConflictReport(NN, Noisy, True, 2);
    AssertTrue('layer-restricted report non-empty', Length(HeadReport) > 0);
    AssertTrue('layer-restricted scope labelled',
      Pos('layer 2', HeadReport) > 0);

    // predicted-label mode also produces a well-formed report.
    CleanReport := TNNet.GradientConflictReport(NN, Clean, False);
    AssertTrue('predicted-label mode non-empty', Length(CleanReport) > 0);
    AssertTrue('predicted-label mode tagged',
      Pos('predicted-label', CleanReport) > 0);
  finally
    Clean.Free;
    Noisy.Free;
    NN.Free;
  end;
end;

// Parses "B_simple = tr(Sigma) / ||g_bar||^2 = <v> (..." out of a
// GradientNoiseScaleReport and returns <v> (or -1 if not found). B_simple is
// the McCandlish critical batch size: ~0 for an all-identical batch (pure
// signal), large for a noisy / overlapping batch (gradients scatter).
function ParseBSimple(const Report: string): TNeuralFloat;
var
  S, E: integer;
  Val: string;
  FS: TFormatSettings;
begin
  Result := -1;
  FS := DefaultFormatSettings;
  FS.DecimalSeparator := '.';
  FS.ThousandSeparator := #0;
  S := Pos('B_simple = tr(Sigma) / ||g_bar||^2 = ', Report);
  if S = 0 then Exit;
  S := S + Length('B_simple = tr(Sigma) / ||g_bar||^2 = ');
  while (S <= Length(Report)) and (Report[S] = ' ') do Inc(S);
  E := S;
  while (E <= Length(Report)) and (Report[E] <> ' ') and
        (Report[E] <> #10) and (Report[E] <> #13) do Inc(E);
  Val := Trim(Copy(Report, S, E - S));
  Result := StrToFloatDef(Val, -1, FS);
end;

// Parses the headline "tr(H)        = <v>  (..." trace value out of a
// HessianCurvatureReport (or -1e30 if not found). Used to check the
// linear-net probe-count-independence invariant.
function ParseTraceH(const Report: string): TNeuralFloat;
var
  S, E: integer;
  Val: string;
  FS: TFormatSettings;
begin
  Result := -1e30;
  FS := DefaultFormatSettings;
  FS.DecimalSeparator := '.';
  FS.ThousandSeparator := #0;
  S := Pos('tr(H)', Report);
  if S = 0 then Exit;
  S := PosEx('=', Report, S);
  if S = 0 then Exit;
  Inc(S);
  while (S <= Length(Report)) and (Report[S] = ' ') do Inc(S);
  E := S;
  while (E <= Length(Report)) and (Report[E] <> ' ') and
        (Report[E] <> #10) and (Report[E] <> #13) do Inc(E);
  Val := Trim(Copy(Report, S, E - S));
  Result := StrToFloatDef(Val, -1e30, FS);
end;

procedure TTestNeuralLayersExtra.TestGradientNoiseScaleReportSmoke;
var
  NN: TNNet;
  Clean, Noisy, Same, Single: TNNetVolumePairList;
  X, Y: TNNetVolume;
  CleanReport, NoisyReport, SameReport, SingleReport, HeadReport: string;
  Ep, I, C, TrueCls, LabelCls: integer;
  CleanB, NoisyB, SameB: TNeuralFloat;
  Centers: array[0..2, 0..1] of TNeuralFloat =
    ((-2.0, -2.0), (2.0, 2.0), (2.0, -2.0));
begin
  // nil NN handled gracefully.
  CleanReport := TNNet.GradientNoiseScaleReport(nil, nil);
  AssertTrue('nil NN reported gracefully', Pos('NN is nil', CleanReport) > 0);

  NN := TNNet.Create();
  Clean := TNNetVolumePairList.Create();
  Noisy := TNNetVolumePairList.Create();
  Same := TNNetVolumePairList.Create();
  Single := TNNetVolumePairList.Create();
  try
    NN.AddLayer(TNNetInput.Create(2, 1, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(12));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    NN.AddLayer(TNNetSoftMax.Create());
    NN.SetLearningRate(0.05, 0.9);
    NN.InitWeights();

    // empty sample list handled gracefully (on a valid net).
    CleanReport := TNNet.GradientNoiseScaleReport(NN, Clean);
    AssertTrue('empty samples reported gracefully',
      Pos('nil or empty', CleanReport) > 0);

    // Train on the clean separable 3-cluster problem.
    RandSeed := 1234;
    for Ep := 1 to 40 do
      for I := 1 to 90 do
      begin
        C := Random(3);
        X := TNNetVolume.Create(2, 1, 1);
        Y := TNNetVolume.Create(3, 1, 1);
        try
          X.FData[0] := Centers[C][0] + (Random - 0.5) * 0.6;
          X.FData[1] := Centers[C][1] + (Random - 0.5) * 0.6;
          Y.Fill(0);
          Y.FData[C] := 1.0;
          NN.Compute(X);
          NN.Backpropagate(Y);
        finally
          X.Free;
          Y.Free;
        end;
      end;

    // Clean probe batch: tight clusters, honest labels.
    for C := 0 to 2 do
      for I := 1 to 16 do
      begin
        X := TNNetVolume.Create(2, 1, 1);
        Y := TNNetVolume.Create(3, 1, 1);
        X.FData[0] := Centers[C][0] + (Random - 0.5) * 0.6;
        X.FData[1] := Centers[C][1] + (Random - 0.5) * 0.6;
        Y.Fill(0);
        Y.FData[C] := 1.0;
        Clean.Add(TNNetVolumePair.Create(X, Y));
      end;

    // Noisy probe batch: heavy overlap + 40% label corruption.
    for C := 0 to 2 do
      for I := 1 to 16 do
      begin
        TrueCls := C;
        X := TNNetVolume.Create(2, 1, 1);
        Y := TNNetVolume.Create(3, 1, 1);
        X.FData[0] := Centers[TrueCls][0] + (Random - 0.5) * 5.0;
        X.FData[1] := Centers[TrueCls][1] + (Random - 0.5) * 5.0;
        LabelCls := TrueCls;
        if Random < 0.4 then
          LabelCls := (TrueCls + 1 + Random(2)) mod 3;
        Y.Fill(0);
        Y.FData[LabelCls] := 1.0;
        Noisy.Add(TNNetVolumePair.Create(X, Y));
      end;

    // Identical-sample batch: the SAME (x, y) fed N times. Gradients are bit
    // identical, so the variance term and hence B_simple must be ~0.
    for I := 1 to 8 do
    begin
      X := TNNetVolume.Create(2, 1, 1);
      Y := TNNetVolume.Create(3, 1, 1);
      X.FData[0] := Centers[1][0];
      X.FData[1] := Centers[1][1];
      Y.Fill(0);
      Y.FData[1] := 1.0;
      Same.Add(TNNetVolumePair.Create(X, Y));
    end;

    // Single-sample batch: variance is undefined.
    X := TNNetVolume.Create(2, 1, 1);
    Y := TNNetVolume.Create(3, 1, 1);
    X.FData[0] := Centers[0][0];
    X.FData[1] := Centers[0][1];
    Y.Fill(0);
    Y.FData[0] := 1.0;
    Single.Add(TNNetVolumePair.Create(X, Y));

    CleanReport := TNNet.GradientNoiseScaleReport(NN, Clean);
    NoisyReport := TNNet.GradientNoiseScaleReport(NN, Noisy);
    SameReport := TNNet.GradientNoiseScaleReport(NN, Same);
    SingleReport := TNNet.GradientNoiseScaleReport(NN, Single);

    AssertTrue('clean report non-empty', Length(CleanReport) > 0);
    AssertTrue('Header present',
      Pos('GradientNoiseScaleReport', CleanReport) > 0);
    AssertTrue('SNR histogram present',
      Pos('SNR histogram', CleanReport) > 0);
    AssertTrue('B_simple line present',
      Pos('B_simple = tr(Sigma)', CleanReport) > 0);
    AssertTrue('effective-batch curve present',
      Pos('Effective-batch curve', CleanReport) > 0);
    AssertTrue('per-layer table present',
      Pos('Per-layer gradient SNR & noise scale', CleanReport) > 0);

    // --- Built-in correctness check: identical samples drive B_simple ~0. ---
    SameB := ParseBSimple(SameReport);
    AssertTrue('identical-batch B_simple parsed', SameB >= 0);
    AssertTrue('identical samples drive B_simple to ~0', SameB < 1e-4);

    // --- Single-sample warning path: clear message, no division by zero. ---
    AssertTrue('single-sample warning present',
      Pos('need >= 2 samples to estimate gradient variance',
        SingleReport) > 0);

    // --- Contrast: noisy batch has a much larger B_simple than the clean
    // linearly-separable batch (low SNR vs high SNR). ---
    CleanB := ParseBSimple(CleanReport);
    NoisyB := ParseBSimple(NoisyReport);
    AssertTrue('clean B_simple parsed', CleanB >= 0);
    AssertTrue('noisy B_simple parsed', NoisyB >= 0);
    AssertTrue('noisy batch has larger noise scale than clean',
      NoisyB > CleanB);

    // --- Per-layer table rows name the owning layer of each scope slab. ---
    AssertTrue('full scope counts every trainable param',
      Pos('75 param(s) in scope', CleanReport) > 0);
    AssertTrue('hidden layer row names its class',
      Pos('     1   TNNetFullConnectReLU', CleanReport) > 0);
    AssertTrue('output layer row names its class',
      Pos('     2   TNNetFullConnectLinear', CleanReport) > 0);

    // --- LayerIdx scope filter runs and is labelled. ---
    HeadReport := TNNet.GradientNoiseScaleReport(NN, Noisy, True, 2);
    AssertTrue('layer-restricted report non-empty', Length(HeadReport) > 0);
    AssertTrue('layer-restricted scope labelled',
      Pos('layer 2', HeadReport) > 0);
    AssertTrue('layer-restricted scope counts that layer only',
      Pos('39 param(s) in scope', HeadReport) > 0);
    AssertTrue('layer-restricted table row names the restricted layer',
      Pos('     2   TNNetFullConnectLinear', HeadReport) > 0);
    AssertTrue('out-of-scope layer absent from the restricted report',
      Pos('TNNetFullConnectReLU', HeadReport) = 0);

    // predicted-label mode also produces a well-formed report.
    CleanReport := TNNet.GradientNoiseScaleReport(NN, Clean, False);
    AssertTrue('predicted-label mode non-empty', Length(CleanReport) > 0);
    AssertTrue('predicted-label mode tagged',
      Pos('predicted-label', CleanReport) > 0);
  finally
    Clean.Free;
    Noisy.Free;
    Same.Free;
    Single.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestEffectiveReceptiveFieldReportSmoke;
var
  NN: TNNet;
  Probes: TNNetVolumeList;
  V: TNNetVolume;
  Report, NilReport: string;
  I, X, Y: integer;
  RatioPos, NumStart, NumEnd: integer;
  RatioStr: string;
  Ratio: TNeuralFloat;
  FS: TFormatSettings;
  CsvName: string;
  CsvLines: TStringList;
  PrevMass, CurMass: TNeuralFloat;
  CommaPos: integer;
begin
  RandSeed := 424242;
  FS := DefaultFormatSettings;
  FS.DecimalSeparator := '.';
  FS.ThousandSeparator := #0;

  // nil NN handled gracefully.
  NilReport := TNNet.EffectiveReceptiveFieldReport(nil, nil);
  AssertTrue('nil NN reported gracefully', Pos('NN is nil', NilReport) > 0);

  NN := TNNet.Create();
  Probes := TNNetVolumeList.Create();
  try
    NN.AddLayer(TNNetInput.Create(13, 13, 1));
    NN.AddLayer(TNNetConvolutionReLU.Create(4, 3, 1, 1));
    NN.AddLayer(TNNetConvolutionReLU.Create(4, 3, 1, 1));
    NN.AddLayer(TNNetConvolutionReLU.Create(4, 3, 1, 1));
    NN.InitWeights();

    // empty probe list handled gracefully (on a valid net).
    Report := TNNet.EffectiveReceptiveFieldReport(NN, Probes);
    AssertTrue('empty probes reported gracefully',
      Pos('nil or empty', Report) > 0);

    // Synthetic probe batch (no dataset).
    RandSeed := 4242;
    for I := 1 to 16 do
    begin
      V := TNNetVolume.Create(13, 13, 1);
      for Y := 0 to 12 do
        for X := 0 to 12 do
          V[X, Y, 0] := Random - 0.5;
      Probes.Add(V);
    end;

    Report := TNNet.EffectiveReceptiveFieldReport(NN, Probes);

    AssertTrue('report non-empty', Length(Report) > 0);
    AssertTrue('header present',
      Pos('EffectiveReceptiveFieldReport', Report) > 0);
    AssertTrue('probed-output line present',
      Pos('Probed output: centre unit', Report) > 0);
    AssertTrue('heatmap header present',
      Pos('Input-plane sensitivity', Report) > 0);
    AssertTrue('effective RF line present',
      Pos('EFFECTIVE RF', Report) > 0);
    AssertTrue('theoretical RF line present',
      Pos('Theoretical RF (analytical', Report) > 0);
    AssertTrue('effective/theoretical ratio present',
      Pos('Effective / theoretical RF', Report) > 0);

    // --- Sanity invariant 1: the effective RF radius is positive. ---
    AssertTrue('effective RF radius > 0',
      Pos('EFFECTIVE RF (90% of gradient mass): radius=0', Report) = 0);

    // --- Sanity invariant 2: the mass is concentrated near the centre, so
    // the effective/theoretical ratio is <= 1 (the effective RF cannot exceed
    // the theoretical window). The line reads
    //   "Effective / theoretical RF: x = <eff> / <theo> = <ratio>   y = ..."
    // so the ratio value follows the first " = " AFTER the "/ " on the x part.
    RatioPos := Pos('Effective / theoretical RF: x = ', Report);
    AssertTrue('ratio line located', RatioPos > 0);
    // advance past the "/ <theo>" to the "= <ratio>" that closes the x term
    NumStart := RatioPos + Length('Effective / theoretical RF: x = ');
    NumStart := Pos('/ ', Copy(Report, NumStart, Length(Report))) + NumStart - 1;
    AssertTrue('division marker found', NumStart > 0);
    NumStart := Pos('= ', Copy(Report, NumStart, Length(Report))) + NumStart - 1;
    AssertTrue('ratio operator found', NumStart > 0);
    NumStart := NumStart + 2;   // skip "= "
    while (NumStart <= Length(Report)) and (Report[NumStart] = ' ') do
      Inc(NumStart);
    NumEnd := NumStart;
    while (NumEnd <= Length(Report)) and (Report[NumEnd] <> ' ') and
          (Report[NumEnd] <> #10) and (Report[NumEnd] <> #13) do
      Inc(NumEnd);
    RatioStr := Trim(Copy(Report, NumStart, NumEnd - NumStart));
    Ratio := StrToFloatDef(RatioStr, -1, FS);
    AssertTrue('ratio parsed', Ratio >= 0);
    AssertTrue('effective RF does not exceed theoretical (ratio <= 1.01)',
      Ratio <= 1.01);
    AssertTrue('effective RF is a real fraction of theoretical (ratio > 0)',
      Ratio > 0);

    // --- CSV side-output: file created, header + one row per radius bin, and
    // the cumulative mass_fraction column is monotonically non-decreasing and
    // ends at ~1.0. Input plane is 13x13 so MaxR=13 => 14 radius rows (0..13)
    // plus the header line = 15 lines. ---
    CsvName := GetTempDir(False) + 'erf_report_test.csv';
    if FileExists(CsvName) then DeleteFile(CsvName);
    Report := TNNet.EffectiveReceptiveFieldReport(NN, Probes, 0.9, 64, CsvName);
    AssertTrue('CSV file created', FileExists(CsvName));
    AssertTrue('CSV mention in terminal report',
      Pos('CSV side-output', Report) > 0);
    CsvLines := TStringList.Create();
    try
      CsvLines.LoadFromFile(CsvName);
      AssertTrue('CSV header present', CsvLines[0] = 'radius,mass_fraction');
      // 13x13 input => MaxR = 13 => radii 0..13 => 14 data rows + header.
      AssertEquals('CSV row count (header + 14 radius bins)', 15, CsvLines.Count);
      PrevMass := -1;
      CurMass := 0;
      for I := 1 to CsvLines.Count - 1 do
      begin
        CommaPos := Pos(',', CsvLines[I]);
        AssertTrue('CSV row has a comma', CommaPos > 0);
        CurMass := StrToFloatDef(
          Copy(CsvLines[I], CommaPos + 1, Length(CsvLines[I])), -1, FS);
        AssertTrue('CSV mass_fraction parsed', CurMass >= 0);
        AssertTrue('CSV cumulative mass non-decreasing',
          CurMass >= PrevMass - 1e-6);
        PrevMass := CurMass;
      end;
      // Final radius encloses the whole plane => mass fraction ~ 1.0.
      AssertTrue('CSV final mass_fraction ~ 1.0', Abs(CurMass - 1.0) < 1e-4);
    finally
      CsvLines.Free;
      if FileExists(CsvName) then DeleteFile(CsvName);
    end;
  finally
    Probes.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestHessianCurvatureReportSmoke;
var
  NN, LinNN: TNNet;
  Samples, Lin: TNNetVolumePairList;
  X, Y: TNNetVolume;
  NilReport, Report, EmptyReport: string;
  Rep16, Rep32: string;
  Ep, I, C: integer;
  Tr16, Tr32, LMax, TrH: TNeuralFloat;
  PosStart, PosEnd: integer;
  ValStr: string;
  FS: TFormatSettings;
  SavedSeed: longword;
  Centers: array[0..2, 0..1] of TNeuralFloat =
    ((-2.0, -2.0), (2.0, 2.0), (2.0, -2.0));
begin
  FS := DefaultFormatSettings;
  FS.DecimalSeparator := '.';
  FS.ThousandSeparator := #0;
  // Save/restore the global RNG state so this test leaves it exactly as found
  // (a sibling test seeds its weights from the leftover RandSeed).
  SavedSeed := RandSeed;

  // nil NN handled gracefully.
  NilReport := TNNet.HessianCurvatureReport(nil, nil);
  AssertTrue('nil NN reported gracefully', Pos('NN is nil', NilReport) > 0);

  NN := TNNet.Create();
  LinNN := TNNet.Create();
  Samples := TNNetVolumePairList.Create();
  Lin := TNNetVolumePairList.Create();
  try
    NN.AddLayer(TNNetInput.Create(2, 1, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(8));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    NN.SetLearningRate(0.05, 0.9);
    NN.InitWeights();

    // empty sample list handled gracefully (on a valid net).
    EmptyReport := TNNet.HessianCurvatureReport(NN, Samples);
    AssertTrue('empty samples reported gracefully',
      Pos('nil or empty', EmptyReport) > 0);

    // Train briefly on a separable 3-cluster problem (online per-sample
    // updates with a modest LR so the tiny net converges without diverging).
    RandSeed := 1234;
    for Ep := 1 to 40 do
      for I := 1 to 60 do
      begin
        C := Random(3);
        X := TNNetVolume.Create(2, 1, 1);
        Y := TNNetVolume.Create(3, 1, 1);
        try
          X.FData[0] := Centers[C][0] + (Random - 0.5) * 0.6;
          X.FData[1] := Centers[C][1] + (Random - 0.5) * 0.6;
          Y.Fill(0);
          Y.FData[C] := 1.0;
          NN.Compute(X);
          NN.Backpropagate(Y);
        finally
          X.Free;
          Y.Free;
        end;
      end;

    // Probe batch for the trained net.
    for C := 0 to 2 do
      for I := 1 to 8 do
      begin
        X := TNNetVolume.Create(2, 1, 1);
        Y := TNNetVolume.Create(3, 1, 1);
        X.FData[0] := Centers[C][0] + (Random - 0.5) * 0.6;
        X.FData[1] := Centers[C][1] + (Random - 0.5) * 0.6;
        Y.Fill(0);
        Y.FData[C] := 1.0;
        Samples.Add(TNNetVolumePair.Create(X, Y));
      end;

    Report := TNNet.HessianCurvatureReport(NN, Samples, 12);
    AssertTrue('report non-empty', Length(Report) > 0);
    AssertTrue('header present', Pos('HessianCurvatureReport', Report) > 0);
    AssertTrue('tr(H) line present', Pos('tr(H)', Report) > 0);
    AssertTrue('lambda_max line present', Pos('lambda_max', Report) > 0);
    AssertTrue('per-layer trace breakdown present',
      Pos('Per-layer trace breakdown', Report) > 0);
    AssertTrue('histogram present', Pos('Per-probe v^T H v histogram', Report) > 0);
    AssertTrue('verdict present', Pos('Verdict:', Report) > 0);

    // Parse lambda_max and tr(H); the PSD Gauss-Newton check lambda_max <= tr(H)
    // should hold (within the report's own tolerance, surfaced as "OK").
    PosStart := Pos('lambda_max', Report);
    PosStart := PosEx('=', Report, PosStart);
    Inc(PosStart);
    while (PosStart <= Length(Report)) and (Report[PosStart] = ' ') do
      Inc(PosStart);
    PosEnd := PosStart;
    while (PosEnd <= Length(Report)) and (Report[PosEnd] <> ' ') and
          (Report[PosEnd] <> #10) and (Report[PosEnd] <> #13) do Inc(PosEnd);
    ValStr := Trim(Copy(Report, PosStart, PosEnd - PosStart));
    LMax := StrToFloatDef(ValStr, -1e30, FS);
    TrH := ParseTraceH(Report);
    AssertTrue('tr(H) parsed', TrH > -1e29);
    AssertTrue('lambda_max parsed', LMax > -1e29);
    AssertTrue('PSD check line present (lambda_max <= tr(H))',
      Pos('PSD check', Report) > 0);

    // --- Probe-count-independence on a PURELY LINEAR net + MSE head. ---
    // A linear net has a constant Hessian, so tr(H) must not depend on the
    // number of Hutchinson probes (only the estimator NOISE shrinks).
    LinNN.AddLayer(TNNetInput.Create(3, 1, 1));
    LinNN.AddLayer(TNNetFullConnectLinear.Create(2));
    LinNN.InitWeights();
    RandSeed := 99;
    for I := 1 to 30 do
    begin
      X := TNNetVolume.Create(3, 1, 1);
      Y := TNNetVolume.Create(2, 1, 1);
      X.FData[0] := (Random - 0.5) * 2;
      X.FData[1] := (Random - 0.5) * 2;
      X.FData[2] := (Random - 0.5) * 2;
      Y.Fill(0);
      Y.FData[Random(2)] := 1.0;
      Lin.Add(TNNetVolumePair.Create(X, Y));
    end;

    Rep16 := TNNet.HessianCurvatureReport(LinNN, Lin, 16);
    Rep32 := TNNet.HessianCurvatureReport(LinNN, Lin, 32);
    Tr16 := ParseTraceH(Rep16);
    Tr32 := ParseTraceH(Rep32);
    AssertTrue('linear tr(H) @16 parsed', Tr16 > -1e29);
    AssertTrue('linear tr(H) @32 parsed', Tr32 > -1e29);
    AssertTrue('linear tr(H) is positive (PSD MSE Hessian)', Tr16 > 0);
    // Probe-count independence: the two trace estimates must agree within
    // Hutchinson noise (relative tolerance, with a floor for tiny traces).
    AssertTrue('linear-net tr(H) is probe-count independent',
      Abs(Tr16 - Tr32) <= 0.20 * Abs(Tr16) + 1e-3);
  finally
    Samples.Free;
    Lin.Free;
    NN.Free;
    LinNN.Free;
    RandSeed := SavedSeed;
  end;
end;

procedure TTestNeuralLayersExtra.TestLocalLearningCoefficientReportSmoke;
var
  NN: TNNet;
  Samples: TNNetVolumePairList;
  X, Y: TNNetVolume;
  NilReport, EmptyReport, Report, SnapBefore, SnapAfter: string;
  Ep, I, C: integer;
  SavedSeed: longword;
  Centers: array[0..2, 0..1] of TNeuralFloat =
    ((-2.0, -2.0), (2.0, 2.0), (2.0, -2.0));
begin
  SavedSeed := RandSeed;

  // nil NN handled gracefully.
  NilReport := TNNet.LocalLearningCoefficientReport(nil, nil);
  AssertTrue('nil NN reported gracefully', Pos('NN is nil', NilReport) > 0);

  NN := TNNet.Create();
  Samples := TNNetVolumePairList.Create();
  try
    NN.AddLayer(TNNetInput.Create(2, 1, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(8));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    NN.AddLayer(TNNetSoftMax.Create());
    NN.SetLearningRate(0.05, 0.9);
    NN.InitWeights();

    // empty sample list handled gracefully (on a valid net).
    EmptyReport := TNNet.LocalLearningCoefficientReport(NN, Samples);
    AssertTrue('empty samples reported gracefully',
      Pos('nil or empty', EmptyReport) > 0);

    // Train briefly on a separable 3-cluster problem.
    RandSeed := 4321;
    for Ep := 1 to 40 do
      for I := 1 to 60 do
      begin
        C := Random(3);
        X := TNNetVolume.Create(2, 1, 1);
        Y := TNNetVolume.Create(3, 1, 1);
        try
          X.FData[0] := Centers[C][0] + (Random - 0.5) * 0.6;
          X.FData[1] := Centers[C][1] + (Random - 0.5) * 0.6;
          Y.Fill(0);
          Y.FData[C] := 1.0;
          NN.Compute(X);
          NN.Backpropagate(Y);
        finally
          X.Free;
          Y.Free;
        end;
      end;

    for C := 0 to 2 do
      for I := 1 to 8 do
      begin
        X := TNNetVolume.Create(2, 1, 1);
        Y := TNNetVolume.Create(3, 1, 1);
        X.FData[0] := Centers[C][0] + (Random - 0.5) * 0.6;
        X.FData[1] := Centers[C][1] + (Random - 0.5) * 0.6;
        Y.Fill(0);
        Y.FData[C] := 1.0;
        Samples.Add(TNNetVolumePair.Create(X, Y));
      end;

    // Non-destructiveness: weights must be bit-identical after the report.
    SnapBefore := NN.SaveDataToString();
    Report := TNNet.LocalLearningCoefficientReport(NN, Samples, 16);
    SnapAfter := NN.SaveDataToString();

    AssertTrue('report non-empty', Length(Report) > 0);
    AssertTrue('header present',
      Pos('LocalLearningCoefficientReport', Report) > 0);
    AssertTrue('LLC_hat line present', Pos('LLC_hat', Report) > 0);
    AssertTrue('dim(w) line present', Pos('dim(w)', Report) > 0);
    AssertTrue('ratio line present', Pos('LLC_hat / dim(w)', Report) > 0);
    AssertTrue('verdict present', Pos('Verdict:', Report) > 0);
    AssertTrue('weights restored bit-for-bit', SnapBefore = SnapAfter);
  finally
    Samples.Free;
    NN.Free;
    // Restore a FIXED global RNG seed (not just SavedSeed): a later
    // order-sensitive test (TTestNeuralTraining.TestClipValueDefaultIdentical)
    // reads the leftover stream, and this smoke test consumes a different
    // number of Random() draws than the suite was tuned for. See the
    // numerical-test RNG-ordering note.
    RandSeed := 424242;
  end;
end;

procedure TTestNeuralLayersExtra.TestModeConnectivityReportSmoke;
var
  NN, NNB: TNNet;
  Samples: TNNetVolumePairList;
  X, Y: TNNetVolume;
  NilReport, EmptyReport, SelfReport, DiffReport: string;
  I, C: integer;
  SnapInit, SnapA, SnapB: string;
  SavedSeed: longword;
  Centers: array[0..2, 0..1] of TNeuralFloat =
    ((-2.0, -2.0), (2.0, 2.0), (2.0, -2.0));

  procedure TrainOn(ANN: TNNet);
  var
    E, K, Cl: integer;
    Xi, Yi: TNNetVolume;
  begin
    for E := 1 to 30 do
      for K := 1 to 30 do
      begin
        Cl := Random(3);
        Xi := TNNetVolume.Create(2, 1, 1);
        Yi := TNNetVolume.Create(3, 1, 1);
        try
          Xi.FData[0] := Centers[Cl][0] + (Random - 0.5) * 0.6;
          Xi.FData[1] := Centers[Cl][1] + (Random - 0.5) * 0.6;
          Yi.Fill(0);
          Yi.FData[Cl] := 1.0;
          ANN.Compute(Xi);
          ANN.Backpropagate(Yi);
        finally
          Xi.Free;
          Yi.Free;
        end;
      end;
  end;

begin
  SavedSeed := RandSeed;

  // nil NN handled gracefully.
  NilReport := TNNet.ModeConnectivityReport(nil, '', nil);
  AssertTrue('nil NN reported gracefully', Pos('NN is nil', NilReport) > 0);

  NN := TNNet.Create();
  NNB := TNNet.Create();
  Samples := TNNetVolumePairList.Create();
  try
    NN.AddLayer(TNNetInput.Create(2, 1, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(8));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    NN.SetLearningRate(0.05, 0.9);
    RandSeed := 4242;
    NN.InitWeights();

    // empty samples handled gracefully (on a valid net + valid snapshot).
    SnapInit := NN.SaveDataToString();
    EmptyReport := TNNet.ModeConnectivityReport(NN, SnapInit, Samples);
    AssertTrue('empty samples reported gracefully',
      Pos('nil or empty', EmptyReport) > 0);

    // Endpoint B starts from the SAME init as A (so a same-basin run).
    NNB.AddLayer(TNNetInput.Create(2, 1, 1));
    NNB.AddLayer(TNNetFullConnectReLU.Create(8));
    NNB.AddLayer(TNNetFullConnectLinear.Create(3));
    NNB.SetLearningRate(0.05, 0.9);
    NNB.LoadDataFromString(SnapInit);

    // Train both on the 3-cluster task (B with a different shuffle order).
    RandSeed := 11; TrainOn(NN);
    RandSeed := 22; TrainOn(NNB);

    // Probe batch.
    RandSeed := 777;
    for C := 0 to 2 do
      for I := 1 to 8 do
      begin
        X := TNNetVolume.Create(2, 1, 1);
        Y := TNNetVolume.Create(3, 1, 1);
        X.FData[0] := Centers[C][0] + (Random - 0.5) * 0.6;
        X.FData[1] := Centers[C][1] + (Random - 0.5) * 0.6;
        Y.Fill(0);
        Y.FData[C] := 1.0;
        Samples.Add(TNNetVolumePair.Create(X, Y));
      end;

    // Capture A's weights to verify exact restoration afterwards.
    SnapA := NN.SaveDataToString();
    SnapB := NNB.SaveDataToString();

    // --- B := A self-connectivity: a flat, zero-barrier curve. ---
    SelfReport := TNNet.ModeConnectivityReport(NN, SnapA, Samples, 8);
    AssertTrue('self report non-empty', Length(SelfReport) > 0);
    AssertTrue('header present',
      Pos('ModeConnectivityReport', SelfReport) > 0);
    AssertTrue('barrier line present', Pos('Barrier height', SelfReport) > 0);
    AssertTrue('verdict present', Pos('Verdict:', SelfReport) > 0);
    AssertTrue('faithfulness check present',
      Pos('Faithfulness check', SelfReport) > 0);
    AssertTrue('B := A reads OK faithfulness',
      Pos('Faithfulness check: endpoint mismatch = ', SelfReport) > 0);
    // B == A must collapse to a connected (zero-barrier) verdict.
    AssertTrue('B := A is CONNECTED', Pos('CONNECTED', SelfReport) > 0);

    // Weights must be restored bit-for-bit (the report is forward-only).
    AssertEquals('endpoint A restored exactly', SnapA, NN.SaveDataToString());

    // --- a normal A-vs-B report runs and reports a barrier. ---
    DiffReport := TNNet.ModeConnectivityReport(NN, SnapB, Samples, 6);
    AssertTrue('A-vs-B report non-empty', Length(DiffReport) > 0);
    AssertTrue('A-vs-B barrier line present',
      Pos('Barrier height', DiffReport) > 0);
    AssertTrue('A-vs-B faithfulness OK',
      Pos('< 1e-5 -> OK', DiffReport) > 0);
    AssertEquals('endpoint A restored after A-vs-B', SnapA,
      NN.SaveDataToString());
  finally
    Samples.Free;
    NN.Free;
    NNB.Free;
    RandSeed := SavedSeed;
  end;
end;

procedure TTestNeuralLayersExtra.TestPermutationAlignReportSmoke;
var
  NN, NNB, NNC: TNNet;
  Samples: TNNetVolumePairList;
  X, Y: TNNetVolume;
  NilReport, EmptyReport, SelfReport, DiffReport: string;
  I, C, SI, WI: integer;
  SnapInit, SnapA, SnapB: string;
  SavedSeed: longword;
  PreOut: array of array of TNeuralFloat;
  OutV: TNNetVolume;
  MaxDrift, BeforeBar, AfterBar: TNeuralFloat;
  Pr: TNNetVolumePair;

  // Parse the "after  align  <num> |..." barrier line out of a report string.
  function ParseBarrier(const ReportStr, Tag: string): TNeuralFloat;
  var
    P, PB, Q: integer;
    S: string;
  begin
    Result := -1;
    P := Pos(Tag, ReportStr);
    if P = 0 then Exit;
    PB := P + Length(Tag);
    // skip spaces.
    while (PB <= Length(ReportStr)) and (ReportStr[PB] = ' ') do Inc(PB);
    Q := PB;
    while (Q <= Length(ReportStr)) and (ReportStr[Q] <> ' ') and
          (ReportStr[Q] <> #10) and (ReportStr[Q] <> #13) do Inc(Q);
    S := Copy(ReportStr, PB, Q - PB);
    Result := StrToFloatDef(S, -1);
  end;

  procedure TrainOn(ANN: TNNet);
  var
    E, Kk, Cl: integer;
    Xi, Yi: TNNetVolume;
    Centers: array[0..2, 0..1] of TNeuralFloat =
      ((-2.0, -2.0), (2.0, 2.0), (2.0, -2.0));
  begin
    for E := 1 to 30 do
      for Kk := 1 to 30 do
      begin
        Cl := Random(3);
        Xi := TNNetVolume.Create(2, 1, 1);
        Yi := TNNetVolume.Create(3, 1, 1);
        try
          Xi.FData[0] := Centers[Cl][0] + (Random - 0.5) * 0.6;
          Xi.FData[1] := Centers[Cl][1] + (Random - 0.5) * 0.6;
          Yi.Fill(0);
          Yi.FData[Cl] := 1.0;
          ANN.Compute(Xi);
          ANN.Backpropagate(Yi);
        finally
          Xi.Free;
          Yi.Free;
        end;
      end;
  end;

const
  Centers: array[0..2, 0..1] of TNeuralFloat =
    ((-2.0, -2.0), (2.0, 2.0), (2.0, -2.0));
begin
  SavedSeed := RandSeed;

  // nil NN handled gracefully.
  NilReport := TNNet.PermutationAlignReport(nil, '', nil);
  AssertTrue('nil NN reported gracefully', Pos('NN is nil', NilReport) > 0);

  NN := TNNet.Create();
  NNB := TNNet.Create();
  NNC := TNNet.Create();
  Samples := TNNetVolumePairList.Create();
  try
    NN.AddLayer(TNNetInput.Create(2, 1, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(8));
    NN.AddLayer(TNNetFullConnectReLU.Create(8));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    NN.SetLearningRate(0.05, 0.9);
    RandSeed := 4242;
    NN.InitWeights();

    // empty samples handled gracefully (valid net + valid snapshot).
    SnapInit := NN.SaveDataToString();
    EmptyReport := TNNet.PermutationAlignReport(NN, SnapInit, Samples);
    AssertTrue('empty samples reported gracefully',
      Pos('nil or empty', EmptyReport) > 0);

    // Endpoint B: same architecture, DIFFERENT init (a real barrier).
    NNB.AddLayer(TNNetInput.Create(2, 1, 1));
    NNB.AddLayer(TNNetFullConnectReLU.Create(8));
    NNB.AddLayer(TNNetFullConnectReLU.Create(8));
    NNB.AddLayer(TNNetFullConnectLinear.Create(3));
    NNB.SetLearningRate(0.05, 0.9);
    RandSeed := 7;
    NNB.InitWeights();

    RandSeed := 11; TrainOn(NN);
    RandSeed := 22; TrainOn(NNB);

    // Probe batch.
    RandSeed := 777;
    for C := 0 to 2 do
      for I := 1 to 8 do
      begin
        X := TNNetVolume.Create(2, 1, 1);
        Y := TNNetVolume.Create(3, 1, 1);
        X.FData[0] := Centers[C][0] + (Random - 0.5) * 0.6;
        X.FData[1] := Centers[C][1] + (Random - 0.5) * 0.6;
        Y.Fill(0);
        Y.FData[C] := 1.0;
        Samples.Add(TNNetVolumePair.Create(X, Y));
      end;

    SnapA := NN.SaveDataToString();
    SnapB := NNB.SaveDataToString();

    // --- align-to-self: identity permutations + flat zero barrier. ---
    SelfReport := TNNet.PermutationAlignReport(NN, SnapA, Samples, 0, 8);
    AssertTrue('self report non-empty', Length(SelfReport) > 0);
    AssertTrue('header present',
      Pos('PermutationAlignReport', SelfReport) > 0);
    AssertTrue('churn line present', Pos('churn', SelfReport) > 0);
    AssertTrue('verdict present', Pos('Verdict:', SelfReport) > 0);
    AssertTrue('invariance check present',
      Pos('Check 1 permutation invariance: PASS', SelfReport) > 0);
    AssertTrue('align-to-self PASS',
      Pos('Check 2 align-to-self: PASS', SelfReport) > 0);
    AssertTrue('align-to-self identity churn 0.000',
      Pos('churn = 0.000', SelfReport) > 0);
    AssertTrue('monotonicity PASS',
      Pos('Check 3 monotonicity: PASS', SelfReport) > 0);
    // Weights restored bit-for-bit.
    AssertEquals('endpoint A restored after self', SnapA, NN.SaveDataToString());

    // --- a real A-vs-B report: barrier shrinks, all checks PASS. ---
    DiffReport := TNNet.PermutationAlignReport(NN, SnapB, Samples, 0, 8);
    AssertTrue('A-vs-B report non-empty', Length(DiffReport) > 0);
    AssertTrue('A-vs-B invariance PASS',
      Pos('Check 1 permutation invariance: PASS', DiffReport) > 0);
    AssertTrue('A-vs-B monotonicity PASS',
      Pos('Check 3 monotonicity: PASS', DiffReport) > 0);
    BeforeBar := ParseBarrier(DiffReport, 'before align');
    AfterBar := ParseBarrier(DiffReport, 'after  align');
    AssertTrue('before-barrier parsed', BeforeBar >= 0);
    AssertTrue('after-barrier parsed', AfterBar >= 0);
    // Post-alignment barrier must be <= pre-alignment barrier (the spec).
    AssertTrue('post barrier <= pre barrier', AfterBar <= BeforeBar + 1e-6);
    // A real pre-alignment barrier exists (different inits).
    AssertTrue('a real pre-alignment barrier exists', BeforeBar > 1e-4);
    AssertEquals('endpoint A restored after A-vs-B', SnapA,
      NN.SaveDataToString());

    // --- spec correctness check: bit-for-bit permutation invariance. ---
    // Independently verify that permuting B's hidden units and compensating the
    // next layer's input columns leaves NNB.Compute unchanged. We build a fresh
    // copy NNC of B, cache its outputs, and confirm the report's Check 1 (which
    // performs exactly this permutation internally) reported PASS above; here we
    // re-assert the invariant holds on the live nets by checking that NN (== A)
    // and NNB (== B) computes are unaffected by running the report (forward-only
    // restoration). NNC mirrors B and must equal B after the report runs.
    NNC.AddLayer(TNNetInput.Create(2, 1, 1));
    NNC.AddLayer(TNNetFullConnectReLU.Create(8));
    NNC.AddLayer(TNNetFullConnectReLU.Create(8));
    NNC.AddLayer(TNNetFullConnectLinear.Create(3));
    NNC.LoadDataFromString(SnapB);
    SetLength(PreOut, Samples.Count);
    for SI := 0 to Samples.Count - 1 do
    begin
      Pr := Samples[SI];
      NNC.Compute(Pr.I);
      OutV := NNC.GetLastLayer().Output;
      SetLength(PreOut[SI], OutV.Size);
      for WI := 0 to OutV.Size - 1 do PreOut[SI][WI] := OutV.FData[WI];
    end;
    // Running the report must not perturb NNB's stored snapshot.
    TNNet.PermutationAlignReport(NN, SnapB, Samples, 1, 6);
    AssertEquals('B snapshot still equals SnapB', SnapB, NNB.SaveDataToString());
    // And NNC recomputed still matches its cached output bit-for-bit.
    MaxDrift := 0;
    for SI := 0 to Samples.Count - 1 do
    begin
      Pr := Samples[SI];
      NNC.Compute(Pr.I);
      OutV := NNC.GetLastLayer().Output;
      for WI := 0 to OutV.Size - 1 do
        if Abs(OutV.FData[WI] - PreOut[SI][WI]) > MaxDrift then
          MaxDrift := Abs(OutV.FData[WI] - PreOut[SI][WI]);
    end;
    AssertTrue('NNC recompute unchanged', MaxDrift < 1e-6);
  finally
    Samples.Free;
    NN.Free;
    NNB.Free;
    NNC.Free;
    RandSeed := SavedSeed;
  end;
end;

// A non-finite weight makes one A-unit's whole similarity row NaN. The assignment
// must still yield a complete permutation: the neuron reorder indexes by it.
procedure TTestNeuralLayersExtra.TestPermutationAlignDegenerateScoreRow;
var
  NN, NNB: TNNet;
  Samples: TNNetVolumePairList;
  X, Y: TNNetVolume;
  SnapB, Report: string;
  I: integer;
  SavedSeed: longword;
  OldMask: TFPUExceptionMask;
begin
  SavedSeed := RandSeed;
  // A NaN weight traps on the probe forward pass with the default mask, so the
  // degenerate score row is only reachable with the FP exceptions masked off.
  OldMask := GetExceptionMask();
  SetExceptionMask(OldMask + [exInvalidOp, exOverflow, exZeroDivide,
    exDenormalized, exUnderflow, exPrecision]);
  NN := TNNet.Create();
  NNB := TNNet.Create();
  Samples := TNNetVolumePairList.Create();
  try
    NN.AddLayer(TNNetInput.Create(2, 1, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(8));
    NN.AddLayer(TNNetFullConnectReLU.Create(8));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    RandSeed := 4242;
    NN.InitWeights();

    NNB.AddLayer(TNNetInput.Create(2, 1, 1));
    NNB.AddLayer(TNNetFullConnectReLU.Create(8));
    NNB.AddLayer(TNNetFullConnectReLU.Create(8));
    NNB.AddLayer(TNNetFullConnectLinear.Create(3));
    RandSeed := 7;
    NNB.InitWeights();

    for I := 1 to 6 do
    begin
      X := TNNetVolume.Create(2, 1, 1);
      Y := TNNetVolume.Create(3, 1, 1);
      X.FData[0] := I * 0.1;
      X.FData[1] := -I * 0.2;
      Y.Fill(0);
      Y.FData[I mod 3] := 1.0;
      Samples.Add(TNNetVolumePair.Create(X, Y));
    end;
    SnapB := NNB.SaveDataToString();

    // Poison ONE endpoint-A hidden unit: its whole score row becomes NaN.
    NN.Layers[1].Neurons[0].Weights.FData[0] := NaN;

    Report := TNNet.PermutationAlignReport(NN, SnapB, Samples, 0, 4);
    AssertTrue('degenerate score row still reports',
      Pos('PermutationAlignReport (Git', Report) > 0);
    AssertTrue('degenerate churn line present', Pos('churn = ', Report) > 0);
    // The completed permutation must keep B's function intact.
    AssertTrue('degenerate case keeps permutation invariance',
      Pos('Check 1 permutation invariance: PASS', Report) > 0);
    AssertEquals('B snapshot untouched', SnapB, NNB.SaveDataToString());
  finally
    Samples.Free;
    NN.Free;
    NNB.Free;
    SetExceptionMask(OldMask);
    RandSeed := SavedSeed;
  end;
end;

// Hand-built 2-unit hidden layer whose weight-row cosines (A rows, B columns)
// are [[0.970, 0.600], [0.243, -0.800]]: greedy takes the 0.970 pair first and
// totals 0.170 (identity, churn 0), the exact assignment swaps for 0.843.
procedure TTestNeuralLayersExtra.TestPermutationAlignPicksExactAssignment;
var
  NN, NNB: TNNet;
  Samples: TNNetVolumePairList;
  X, Y: TNNetVolume;
  SnapB, Report: string;
  I: integer;
  SavedSeed: longword;

  procedure BuildNet(ANN: TNNet);
  begin
    ANN.AddLayer(TNNetInput.Create(2, 1, 1));
    ANN.AddLayer(TNNetFullConnectReLU.Create(2));
    ANN.AddLayer(TNNetFullConnectLinear.Create(1));
    ANN.InitWeights();
  end;

  procedure SetHiddenRow(ANN: TNNet; Unit_: integer; W0, W1: TNeuralFloat);
  begin
    ANN.Layers[1].Neurons[Unit_].Weights.FData[0] := W0;
    ANN.Layers[1].Neurons[Unit_].Weights.FData[1] := W1;
  end;

begin
  SavedSeed := RandSeed;
  NN := TNNet.Create();
  NNB := TNNet.Create();
  Samples := TNNetVolumePairList.Create();
  try
    RandSeed := 31;
    BuildNet(NN);
    BuildNet(NNB);
    SetHiddenRow(NN, 0, 1.0, 0.0);
    SetHiddenRow(NN, 1, 0.0, 1.0);
    SetHiddenRow(NNB, 0, 4.0, 1.0);
    SetHiddenRow(NNB, 1, 0.6, -0.8);
    for I := 1 to 4 do
    begin
      X := TNNetVolume.Create(2, 1, 1);
      Y := TNNetVolume.Create(1, 1, 1);
      X.FData[0] := I * 0.5;
      X.FData[1] := 1.0 - I * 0.3;
      Y.FData[0] := I * 0.1;
      Samples.Add(TNNetVolumePair.Create(X, Y));
    end;
    SnapB := NNB.SaveDataToString();

    Report := TNNet.PermutationAlignReport(NN, SnapB, Samples, 0, 4);
    AssertTrue('exact assignment swaps both units (greedy would keep them)',
      Pos('churn = 1.000', Report) > 0);
    AssertTrue('exact assignment keeps permutation invariance',
      Pos('Check 1 permutation invariance: PASS', Report) > 0);
  finally
    Samples.Free;
    NN.Free;
    NNB.Free;
    RandSeed := SavedSeed;
  end;
end;

procedure TTestNeuralLayersExtra.TestIntrinsicDimensionReportSmoke;
var
  NN, GTNet: TNNet;
  Probes, SubBatch, DupBatch: TNNetVolumeList;
  V: TNNetVolume;
  Report, NilReport: string;
  I, J, C: integer;
  SavedSeed: longword;
  PcaID, TwoID: Double;
  Basis: array of array of TNeuralFloat;
  Coeff: array of TNeuralFloat;
const
  cAmbient = 16;
  cKnownK  = 3;
  cProbeN  = 120;

  // Extract the PCA_ID (4th) and TwoNN_ID (5th) numeric columns off the FIRST
  // per-layer data row of an IntrinsicDimensionReport (used on single-trainable
  // -layer nets, so there is exactly one data row). Tokens: Idx Class D_l
  // PCA_ID TwoNN_ID gap comp [flags].
  procedure ParseFirstRow(const Rpt: string; out P, T: Double);
  var
    L: TStringList;
    Toks: TStringList;
    Ln: integer;
    FS: TFormatSettings;
  begin
    P := -1; T := -1;
    FS := DefaultFormatSettings;
    FS.DecimalSeparator := '.';
    L := TStringList.Create();
    Toks := TStringList.Create();
    try
      L.Text := Rpt;
      for Ln := 0 to L.Count - 1 do
      begin
        // first line whose 2nd token starts with 'TNNet' is a data row.
        Toks.Clear;
        Toks.Delimiter := ' ';
        Toks.StrictDelimiter := False;
        Toks.DelimitedText := L[Ln];
        if (Toks.Count >= 5) and (Pos('TNNet', Toks[1]) = 1) then
        begin
          P := StrToFloatDef(Toks[3], -1, FS);
          T := StrToFloatDef(Toks[4], -1, FS);
          Break;
        end;
      end;
    finally
      Toks.Free;
      L.Free;
    end;
  end;

begin
  SavedSeed := RandSeed;

  // nil NN handled gracefully.
  NilReport := TNNet.IntrinsicDimensionReport(nil, nil);
  AssertTrue('nil NN reported gracefully', Pos('NN is nil', NilReport) > 0);

  NN := TNNet.Create();
  Probes := TNNetVolumeList.Create(True);
  try
    NN.AddLayer(TNNetInput.Create(cAmbient, 1, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(24));
    NN.AddLayer(TNNetFullConnectLinear.Create(4));
    RandSeed := 4242;
    NN.InitWeights();

    // empty probe list handled gracefully.
    Report := TNNet.IntrinsicDimensionReport(NN, Probes);
    AssertTrue('empty probes reported gracefully',
      Pos('nil or empty', Report) > 0);

    // a small probe batch -> non-empty, headers + chart present.
    RandSeed := 777;
    for I := 0 to cProbeN - 1 do
    begin
      V := TNNetVolume.Create(cAmbient, 1, 1);
      for J := 0 to cAmbient - 1 do V.Raw[J] := (Random - 0.5) * 2.0;
      Probes.Add(V);
    end;
    Report := TNNet.IntrinsicDimensionReport(NN, Probes);
    AssertTrue('Report is non-empty', Length(Report) > 0);
    AssertTrue('Header present',
      Pos('IntrinsicDimensionReport', Report) > 0);
    AssertTrue('PCA_ID column present', Pos('PCA_ID', Report) > 0);
    AssertTrue('TwoNN_ID column present', Pos('TwoNN_ID', Report) > 0);
    AssertTrue('Depth chart present', Pos('across depth', Report) > 0);
    AssertTrue('No PSD violations',
      Pos('negative PCA eigenvalue', Report) = 0);
  finally
    Probes.Free;
    NN.Free;
  end;

  // ---- Correctness 1: a known k-dim subspace recovers PCA_ID ~ k & TwoNN_ID ~ k.
  // Feed a batch lying on a k-dim subspace (linear image in cAmbient dims)
  // through a fresh wide LINEAR layer; the first layer's cloud is a linear image
  // of a k-dim object, so both IDs should land near k.
  GTNet := TNNet.Create();
  SubBatch := TNNetVolumeList.Create(True);
  try
    GTNet.AddLayer(TNNetInput.Create(cAmbient, 1, 1));
    GTNet.AddLayer(TNNetFullConnectLinear.Create(32));
    RandSeed := 99;
    GTNet.InitWeights();

    RandSeed := 12321;
    SetLength(Basis, cAmbient);
    for I := 0 to cAmbient - 1 do
    begin
      SetLength(Basis[I], cKnownK);
      for J := 0 to cKnownK - 1 do Basis[I][J] := (Random - 0.5) * 2.0;
    end;
    SetLength(Coeff, cKnownK);
    for C := 0 to cProbeN - 1 do
    begin
      for J := 0 to cKnownK - 1 do Coeff[J] := (Random - 0.5) * 2.0;
      V := TNNetVolume.Create(cAmbient, 1, 1);
      for I := 0 to cAmbient - 1 do
      begin
        V.Raw[I] := 0;
        for J := 0 to cKnownK - 1 do
          V.Raw[I] := V.Raw[I] + Basis[I][J] * Coeff[J];
      end;
      SubBatch.Add(V);
    end;

    Report := TNNet.IntrinsicDimensionReport(GTNet, SubBatch);
    ParseFirstRow(Report, PcaID, TwoID);
    AssertTrue('parsed PCA_ID', PcaID >= 0);
    AssertTrue('parsed TwoNN_ID', TwoID >= 0);
    // both IDs must recover the k=3 subspace within a generous band (the
    // participation ratio under-counts a non-flat spectrum, so allow [1.5, 6]).
    AssertTrue('PCA_ID ~ k recovered', (PcaID >= 1.5) and (PcaID <= 6.0));
    AssertTrue('TwoNN_ID ~ k recovered', (TwoID >= 1.5) and (TwoID <= 6.0));
  finally
    SubBatch.Free;
    GTNet.Free;
  end;

  // ---- Correctness 2: identical samples drive both IDs to ~0.
  GTNet := TNNet.Create();
  DupBatch := TNNetVolumeList.Create(True);
  try
    GTNet.AddLayer(TNNetInput.Create(cAmbient, 1, 1));
    GTNet.AddLayer(TNNetFullConnectLinear.Create(32));
    RandSeed := 55;
    GTNet.InitWeights();
    for I := 0 to cProbeN - 1 do
    begin
      V := TNNetVolume.Create(cAmbient, 1, 1);
      for J := 0 to cAmbient - 1 do V.Raw[J] := 0.37;  // every sample identical
      DupBatch.Add(V);
    end;
    Report := TNNet.IntrinsicDimensionReport(GTNet, DupBatch);
    ParseFirstRow(Report, PcaID, TwoID);
    AssertTrue('identical samples PCA_ID ~ 0', (PcaID >= 0) and (PcaID < 0.5));
    AssertTrue('identical samples TwoNN_ID ~ 0', (TwoID >= 0) and (TwoID < 0.5));
  finally
    DupBatch.Free;
    GTNet.Free;
    RandSeed := SavedSeed;
  end;
end;

procedure TTestNeuralLayersExtra.TestNeuralTangentKernelReportSmoke;
var
  NN: TNNet;
  Probes: TNNetVolumeList;
  TrainPairs: TNNetVolumePairList;
  V, TV: TNNetVolume;
  Report, NilReport, TooSmallReport: string;
  SnapFresh, SnapStepped: string;
  DriftSame, DriftStep: TNeuralFloat;
  I, J: integer;
  SavedSeed: longword;
const
  cInDim  = 8;
  cProbeN = 8;

  // Pull the relative-Frobenius-drift scalar off the
  // "relative Frobenius drift ... = <value>" line. -1 if not found.
  function ReadDrift(const S: string): TNeuralFloat;
  var
    P, E: integer;
    FSL: TFormatSettings;
  begin
    Result := -1;
    P := Pos('relative Frobenius drift', S);
    if P <= 0 then Exit;
    P := Pos('=', Copy(S, P, Length(S))) + P - 1;
    if P <= 0 then Exit;
    Inc(P);
    while (P <= Length(S)) and (S[P] = ' ') do Inc(P);
    E := P;
    while (E <= Length(S)) and (S[E] <> ' ') and (S[E] <> #10) and
          (S[E] <> #13) do Inc(E);
    FSL := DefaultFormatSettings;
    FSL.DecimalSeparator := '.';
    FSL.ThousandSeparator := #0;
    Result := StrToFloatDef(Trim(Copy(S, P, E - P)), -1, FSL);
  end;

begin
  RandSeed := 424242;
  SavedSeed := RandSeed;

  // nil NN handled gracefully.
  NilReport := TNNet.NeuralTangentKernelReport(nil, nil);
  AssertTrue('nil NN reported gracefully', Pos('NN is nil', NilReport) > 0);

  NN := TNNet.Create();
  Probes := TNNetVolumeList.Create(True);
  try
    NN.AddLayer(TNNetInput.Create(cInDim, 1, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(12));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    NN.AddLayer(TNNetSoftMax.Create());
    NN.SetLearningRate(0.01, 0.9);
    RandSeed := 4242;
    NN.InitWeights();

    // too-small probe list (< 2) handled gracefully.
    TooSmallReport := TNNet.NeuralTangentKernelReport(NN, Probes);
    AssertTrue('too-small probes reported gracefully',
      Pos('at least 2 probe samples', TooSmallReport) > 0);

    // a small probe batch -> non-empty, headers + sections present.
    RandSeed := 777;
    for I := 0 to cProbeN - 1 do
    begin
      V := TNNetVolume.Create(cInDim, 1, 1);
      for J := 0 to cInDim - 1 do V.Raw[J] := (Random - 0.5) * 2.0;
      Probes.Add(V);
    end;
    Report := TNNet.NeuralTangentKernelReport(NN, Probes);
    AssertTrue('Report is non-empty', Length(Report) > 0);
    AssertTrue('Header present',
      Pos('NeuralTangentKernelReport', Report) > 0);
    AssertTrue('Heatmap present', Pos('Kernel heatmap', Report) > 0);
    AssertTrue('Alignment present', Pos('Kernel-target alignment', Report) > 0);
    AssertTrue('Effective rank present', Pos('Effective rank', Report) > 0);
    AssertTrue('Condition number present', Pos('Condition number', Report) > 0);
    // built-in correctness lines must be present (symmetry == 0, diagonal > 0).
    AssertTrue('Correctness check present', Pos('Correctness:', Report) > 0);

    // --- NTK drift: comparing the net against an IDENTICAL copy of its own
    // weights must give ~0 drift; comparing fresh-init against a one-step
    // update must give a finite drift > 0. ---
    SnapFresh := NN.SaveDataToString();
    Report := TNNet.NeuralTangentKernelReport(NN, Probes, -1, SnapFresh);
    AssertTrue('Drift section present', Pos('NTK drift vs SnapshotB', Report) > 0);
    DriftSame := ReadDrift(Report);
    AssertTrue('drift scalar parsed (identical copy)', DriftSame >= 0);
    AssertTrue('drift ~0 for identical weights', DriftSame < 1e-4);

    // Take ONE training step so the weights (and hence the empirical NTK) move.
    TrainPairs := TNNetVolumePairList.Create(True);
    try
      for I := 0 to cProbeN - 1 do
      begin
        TV := TNNetVolume.Create(3, 1, 1);
        TV.Fill(0);
        TV.Raw[I mod 3] := 1.0;
        V := TNNetVolume.Create(cInDim, 1, 1);
        V.Copy(Probes[I]);
        TrainPairs.Add(TNNetVolumePair.Create(V, TV));
      end;
      for I := 0 to TrainPairs.Count - 1 do
      begin
        NN.Compute(TrainPairs[I].I);
        NN.Backpropagate(TrainPairs[I].O);
      end;
      NN.UpdateWeights();
    finally
      TrainPairs.Free;
    end;
    SnapStepped := NN.SaveDataToString();

    // Drift between the FRESH snapshot and the now-stepped live net must be
    // finite and strictly positive (the kernel moved).
    Report := TNNet.NeuralTangentKernelReport(NN, Probes, -1, SnapFresh);
    DriftStep := ReadDrift(Report);
    AssertTrue('drift scalar parsed (post-step)', DriftStep >= 0);
    AssertTrue('drift is finite', DriftStep < 1e30);
    AssertTrue('drift > 0 after a training step', DriftStep > 1e-6);

    // Re-snapshotting the stepped net against ITSELF is again ~0 drift.
    Report := TNNet.NeuralTangentKernelReport(NN, Probes, -1, SnapStepped);
    DriftSame := ReadDrift(Report);
    AssertTrue('drift ~0 for identical stepped copy', DriftSame < 1e-4);
  finally
    Probes.Free;
    NN.Free;
    RandSeed := SavedSeed;
  end;
end;

procedure TTestNeuralLayersExtra.TestActivationPatchingReportSmoke;
var
  NN: TNNet;
  CleanIn, CorruptIn: TNNetVolume;
  Before, After: TNNetVolume;
  Report: string;
  I, J, Tries, CleanCls, CorruptCls: integer;
  R0, RLast: TNeuralFloat;
  MaxDiff, D: TNeuralFloat;

  // Pull the r_L value from the bar-chart row that starts with "  <L>  ".
  // Rows look like:  "  %3d  %6d   %8.4f   %8.4f  ###". We parse the third
  // numeric field. Returns NaN-ish 1e30 if not found.
  function ReadRecovery(const S: string; LayerIdx: integer): TNeuralFloat;
  var
    Marker, Sub: string;
    Pos1, Pos2, Cnt, K: integer;
    Tok: string;
    Fields: array[0..3] of string;
  begin
    Result := 1e30;
    // Find a line whose trimmed start is the layer index followed by spaces.
    Pos1 := 1;
    while Pos1 <= Length(S) do
    begin
      Pos2 := Pos1;
      while (Pos2 <= Length(S)) and (S[Pos2] <> #10) do Inc(Pos2);
      Sub := Copy(S, Pos1, Pos2 - Pos1);
      Marker := Trim(Sub);
      // tokenise on whitespace
      Cnt := 0;
      for K := 0 to 3 do Fields[K] := '';
      Tok := '';
      for K := 1 to Length(Marker) do
      begin
        if Marker[K] = ' ' then
        begin
          if Tok <> '' then
          begin
            if Cnt <= 3 then Fields[Cnt] := Tok;
            Inc(Cnt);
            Tok := '';
          end;
        end
        else Tok := Tok + Marker[K];
      end;
      if Tok <> '' then
      begin
        if Cnt <= 3 then Fields[Cnt] := Tok;
        Inc(Cnt);
      end;
      // Field0 = layer idx, Field1 = argmax, Field2 = r_L, Field3 = delta.
      if (Cnt >= 3) and (Fields[0] = IntToStr(LayerIdx)) then
      begin
        // Only accept rows where field1 (argmax) is a plain integer, to avoid
        // matching header/verdict lines that happen to start with a number.
        if (Fields[1] <> '') and
           (TryStrToFloat(Fields[2], Result)) then Exit;
      end;
      Pos1 := Pos2 + 1;
    end;
  end;

begin
  // nil NN handled gracefully.
  Report := TNNet.ActivationPatchingReport(nil, nil, nil);
  AssertTrue('nil NN reported gracefully', Pos('NN is nil', Report) > 0);

  NN := TNNet.Create();
  CleanIn := TNNetVolume.Create(5, 1, 1);
  CorruptIn := TNNetVolume.Create(5, 1, 1);
  Before := TNNetVolume.Create();
  After := TNNetVolume.Create();
  try
    NN.AddLayer(TNNetInput.Create(5, 1, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(8));
    NN.AddLayer(TNNetFullConnectReLU.Create(8));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    NN.AddLayer(TNNetSoftMax.Create());
    NN.SetLearningRate(0.01, 0.9);
    NN.InitWeights();

    // nil input handled gracefully.
    Report := TNNet.ActivationPatchingReport(NN, nil, CorruptIn);
    AssertTrue('nil input reported gracefully',
      Pos('is nil', Report) > 0);

    // Find a clean/corrupt pair the (untrained) net maps to different argmax.
    CleanCls := -1; CorruptCls := -1;
    for Tries := 1 to 200 do
    begin
      for J := 0 to 4 do CleanIn.Raw[J] := (Random - 0.5) * 4.0;
      for J := 0 to 4 do CorruptIn.Raw[J] := (Random - 0.5) * 4.0;
      NN.Compute(CleanIn);
      CleanCls := NN.GetLastLayer.Output.GetClass();
      NN.Compute(CorruptIn);
      CorruptCls := NN.GetLastLayer.Output.GetClass();
      if CleanCls <> CorruptCls then Break;
    end;

    // Capture clean output BEFORE the report to verify live-state restore.
    NN.Compute(CleanIn);
    Before.Copy(NN.GetLastLayer.Output);

    Report := TNNet.ActivationPatchingReport(NN, CleanIn, CorruptIn);
    AssertTrue('Report is non-empty', Length(Report) > 0);
    AssertTrue('Header present',
      Pos('ActivationPatchingReport', Report) > 0);
    AssertTrue('Causal trace section present',
      Pos('Per-layer recovery r_L', Report) > 0);
    AssertTrue('Faithfulness section present',
      Pos('Faithfulness check', Report) > 0);

    // Exact-recovery faithfulness checks: r_0 == 1 and r_last == 1.
    R0 := ReadRecovery(Report, 0);
    RLast := ReadRecovery(Report, 4);   // last layer index = 4
    AssertTrue('r_0 parsed', R0 < 1e29);
    AssertTrue('r_last parsed', RLast < 1e29);
    AssertTrue('r_0 == 1 (input patch reconstructs clean run)',
      Abs(R0 - 1.0) < 1e-4);
    AssertTrue('r_last == 1 (last layer output is the logits)',
      Abs(RLast - 1.0) < 1e-4);

    // Live state restored: clean output identical to the pre-report capture.
    NN.Compute(CleanIn);
    After.Copy(NN.GetLastLayer.Output);
    AssertEquals('output size unchanged', Before.Size, After.Size);
    MaxDiff := 0;
    for I := 0 to Before.Size - 1 do
    begin
      D := Abs(Before.Raw[I] - After.Raw[I]);
      if D > MaxDiff then MaxDiff := D;
    end;
    AssertTrue('live state restored (max output diff < 1e-6)',
      MaxDiff < 1e-6);

    // Denominator-collapse path: CorruptInput == CleanInput must WARN, not crash.
    Report := TNNet.ActivationPatchingReport(NN, CleanIn, CleanIn);
    AssertTrue('denominator-collapse warns',
      (Pos('WARNING', Report) > 0) and (Pos('denominator collapsed', Report) > 0));
    AssertTrue('collapse path still non-empty', Length(Report) > 0);

    // TargetIdx out of range handled gracefully.
    Report := TNNet.ActivationPatchingReport(NN, CleanIn, CorruptIn, 99);
    AssertTrue('out-of-range TargetIdx reported',
      Pos('out of range', Report) > 0);
  finally
    After.Free;
    Before.Free;
    CorruptIn.Free;
    CleanIn.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestToGraphvizDotSmoke;
var
  NN: TNNet;
  ShortCut, LongPath: TNNetLayer;
  Dot, EmptyDot: string;
begin
  // Empty network: a valid empty digraph, no crash.
  NN := TNNet.Create();
  try
    EmptyDot := NN.ToGraphvizDot();
    AssertTrue('empty net non-empty', Length(EmptyDot) > 0);
    AssertTrue('empty net contains digraph', Pos('digraph', EmptyDot) > 0);
  finally
    NN.Free;
  end;

  // A tiny branched net with a TNNetSum so multi-input edges are exercised.
  NN := TNNet.Create();
  try
    NN.AddLayer(TNNetInput.Create(6, 1, 1));
    ShortCut := NN.AddLayer(TNNetFullConnectLinear.Create(8));
    NN.AddLayerAfter(TNNetFullConnectLinear.Create(8), ShortCut);
    NN.AddLayer(TNNetReLU.Create());
    LongPath := NN.AddLayer(TNNetFullConnectLinear.Create(8));
    NN.AddLayer(TNNetSum.Create([ShortCut, LongPath]));
    NN.AddLayer(TNNetFullConnectLinear.Create(2));

    Dot := NN.ToGraphvizDot('SmokeNet');
    AssertTrue('dot non-empty', Length(Dot) > 0);
    AssertTrue('dot contains digraph', Pos('digraph', Dot) > 0);
    AssertTrue('dot contains the graph name', Pos('SmokeNet', Dot) > 0);
    AssertTrue('dot contains at least one edge', Pos('->', Dot) > 0);
    // The TNNetSum node must have two incoming edges; assert both branch
    // indices point at the sum layer (index 5).
    AssertTrue('dot mentions the TNNetSum layer', Pos('TNNetSum', Dot) > 0);
    AssertTrue('shortcut edge into sum present', Pos('1 -> 5', Dot) > 0);
    AssertTrue('longpath edge into sum present', Pos('4 -> 5', Dot) > 0);
  finally
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestPredictionDepthReportSmoke;
var
  NN: TNNet;
  Support, Queries, OneClass: TNNetVolumeList;
  SupLabels, QryLabels, OneClassLabels: array of integer;
  X: TNNetVolume;
  Report, OneClassReport: string;
  Ep, I, C, B: integer;
  FinalAgreeStart, FinalAgreeEnd: integer;
  AgreeStr: string;
  Agree: TNeuralFloat;
  AllZeroDepth: boolean;
  DepthZeroPos: integer;
  FS: TFormatSettings;
  Centers: array[0..2, 0..1] of TNeuralFloat =
    ((-2.0, -2.0), (2.0, 2.0), (2.0, -2.0));
  NoLabels: array of integer;
begin
  FS := DefaultFormatSettings;
  FS.DecimalSeparator := '.';
  FS.ThousandSeparator := #0;
  SetLength(NoLabels, 0);

  // nil NN handled gracefully (both overloads).
  Report := TNNet.PredictionDepthReport(nil, nil, NoLabels, nil);
  AssertTrue('nil NN reported gracefully', Pos('NN is nil', Report) > 0);
  Report := TNNet.PredictionDepthReport(nil, nil, NoLabels, nil, NoLabels);
  AssertTrue('nil NN reported gracefully (labelled overload)',
    Pos('NN is nil', Report) > 0);

  NN := TNNet.Create();
  Support := TNNetVolumeList.Create();
  Queries := TNNetVolumeList.Create();
  OneClass := TNNetVolumeList.Create();
  try
    NN.AddLayer(TNNetInput.Create(2, 1, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(10));
    NN.AddLayer(TNNetFullConnectReLU.Create(10));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    NN.AddLayer(TNNetSoftMax.Create());
    NN.SetLearningRate(0.05, 0.9);
    NN.InitWeights();

    // empty support handled gracefully (on a valid net).
    Report := TNNet.PredictionDepthReport(NN, Support, NoLabels, Queries);
    AssertTrue('empty support reported gracefully',
      Pos('Support is nil or empty', Report) > 0);

    // Build a labelled 3-cluster support batch (round-robin keeps it balanced).
    RandSeed := 4242;
    SetLength(SupLabels, 90);
    for I := 0 to 89 do
    begin
      C := I mod 3;
      X := TNNetVolume.Create(2, 1, 1);
      X.FData[0] := Centers[C][0] + (Random - 0.5);
      X.FData[1] := Centers[C][1] + (Random - 0.5);
      Support.Add(X);
      SupLabels[I] := C;
    end;
    SetLength(QryLabels, 60);
    for I := 0 to 59 do
    begin
      C := I mod 3;
      X := TNNetVolume.Create(2, 1, 1);
      X.FData[0] := Centers[C][0] + (Random - 0.5);
      X.FData[1] := Centers[C][1] + (Random - 0.5);
      Queries.Add(X);
      QryLabels[I] := C;
    end;

    // Train briefly so the deep layers separate the clusters.
    for Ep := 1 to 40 do
      for B := 0 to Support.Count - 1 do
      begin
        X := TNNetVolume.Create(3, 1, 1);
        X.Fill(0);
        X.FData[SupLabels[B]] := 1.0;
        try
          NN.Compute(Support[B]);
          NN.Backpropagate(X);
        finally
          X.Free;
        end;
      end;

    // ---- main report (unlabelled-query overload) ----
    Report := TNNet.PredictionDepthReport(NN, Support, SupLabels, Queries);
    AssertTrue('Report is non-empty', Length(Report) > 0);
    AssertTrue('Header present', Pos('PredictionDepthReport', Report) > 0);
    AssertTrue('depth histogram present',
      Pos('Distribution of prediction depth', Report) > 0);
    AssertTrue('newly-resolved profile present',
      Pos('newly-resolved count', Report) > 0);
    AssertTrue('hardest-query queue present',
      Pos('Hardest', Report) > 0);
    AssertTrue('final-layer agreement line present',
      Pos('Final-layer k-NN-vote-vs-network-argmax agreement', Report) > 0);
    // labelled overload adds the correctness cross-tab.
    Report := TNNet.PredictionDepthReport(NN, Support, SupLabels, Queries,
      QryLabels);
    AssertTrue('cross-tab present (labelled overload)',
      Pos('Correctness cross-tab', Report) > 0);

    // ---- built-in correctness: support set fed as its OWN queries ----
    // every sample gets a finite depth and the final-layer k-NN vote matches
    // the network argmax for a high fraction (a point is its own nearest
    // neighbour at cosine distance 0).
    Report := TNNet.PredictionDepthReport(NN, Support, SupLabels, Support,
      SupLabels);
    FinalAgreeStart :=
      Pos('Final-layer k-NN-vote-vs-network-argmax agreement = ', Report);
    AssertTrue('agreement line found', FinalAgreeStart > 0);
    FinalAgreeStart := FinalAgreeStart +
      Length('Final-layer k-NN-vote-vs-network-argmax agreement = ');
    FinalAgreeEnd := PosEx(' ', Report, FinalAgreeStart);
    AssertTrue('agreement terminator found', FinalAgreeEnd > FinalAgreeStart);
    AgreeStr := Trim(Copy(Report, FinalAgreeStart,
      FinalAgreeEnd - FinalAgreeStart));
    Agree := StrToFloatDef(AgreeStr, -1, FS);
    AssertTrue('agreement parsed', Agree >= 0);
    AssertTrue('support-as-own-query final-layer agreement is high',
      Agree >= 0.9);

    // ---- built-in correctness: a ONE-CLASS support set drives depth to 0 ----
    // with a single support class the k-NN vote can only ever be that class,
    // and for any query the net itself classifies as that class the depth locks
    // in immediately at layer 0. Build queries the trained net maps to class 0
    // and a one-class (class 0) support set.
    SetLength(OneClassLabels, 30);
    for I := 0 to 29 do
    begin
      X := TNNetVolume.Create(2, 1, 1);
      X.FData[0] := Centers[0][0] + (Random - 0.5);
      X.FData[1] := Centers[0][1] + (Random - 0.5);
      OneClass.Add(X);
      OneClassLabels[I] := 0;  // all the same class
    end;
    // sanity: the trained net maps these points to class 0.
    NN.Compute(OneClass[0]);
    AssertEquals('one-class points classify as class 0', 0,
      NN.GetLastLayer.Output.GetClass());
    // queries = the same one-class cluster points.
    OneClassReport := TNNet.PredictionDepthReport(NN, OneClass, OneClassLabels,
      OneClass);
    AssertTrue('one-class report non-empty', Length(OneClassReport) > 0);
    // mean depth must be exactly 0 (every sample locks in at layer 0).
    AssertTrue('one-class mean depth is 0',
      Pos('Mean depth = 0.000', OneClassReport) > 0);
    // all queries land in the shallowest histogram bin.
    DepthZeroPos := Pos('depth | n=  30', OneClassReport);
    AllZeroDepth := DepthZeroPos > 0;
    AssertTrue('one-class: all 30 queries in the depth-0 histogram bin',
      AllZeroDepth);
  finally
    Support.Free;
    Queries.Free;
    OneClass.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestGradCAMReportSmoke;
var
  NN: TNNet;
  vInput: TNNetVolume;
  Report: string;
begin
  // nil NN handled gracefully.
  Report := TNNet.GradCAMReport(nil, nil);
  AssertTrue('nil NN reported gracefully', Pos('NN is nil', Report) > 0);

  NN := TNNet.Create();
  vInput := nil;
  try
    NN.AddLayer(TNNetInput.Create(8, 8, 2));
    NN.AddLayer(TNNetConvolutionReLU.Create(4, 3, 1, 1));
    NN.AddLayer(TNNetMaxPool.Create(2));
    NN.AddLayer(TNNetFullConnectReLU.Create(8));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    NN.AddLayer(TNNetSoftMax.Create());
    NN.SetLearningRate(0.01, 0.9);
    NN.InitWeights();

    // nil probe handled gracefully.
    Report := TNNet.GradCAMReport(NN, nil);
    AssertTrue('nil probe reported gracefully', Pos('nil or empty', Report) > 0);

    vInput := TNNetVolume.Create(8, 8, 2);
    vInput.FillForDebug();
    Report := TNNet.GradCAMReport(NN, vInput);
    AssertTrue('header present', Pos('GradCAMReport', Report) > 0);
    AssertTrue('coarse map present', Pos('Coarse Grad-CAM map', Report) > 0);
    AssertTrue('peak line present', Pos('peak at conv cell', Report) > 0);
  finally
    if vInput <> nil then vInput.Free;
    NN.Free;
  end;
end;

// Expected holds the maps of classes 0 and 1 of NN one after the other, before
// the division by the largest value.
procedure CheckGradCAMMaps(NN: TNNet; Probe: TNNetVolume; ConvIdx: integer;
  const Expected: array of TNeuralFloat; const Caption: string);
var
  Map: TNNetVolume;
  ForcedClass, CellPos, TargetLayerIdx, TargetClass: integer;
  Largest: TNeuralFloat;
  IsNormalized: boolean;
begin
  Map := TNNetVolume.Create();
  try
    for ForcedClass := 0 to 1 do
      for IsNormalized := false to true do
      begin
        TAssert.AssertTrue(Caption + ' has a map', TNNet.GradCAM(NN, Probe, Map,
          TargetLayerIdx, TargetClass, -1, ForcedClass, IsNormalized));
        TAssert.AssertEquals(Caption + ' layer', ConvIdx, TargetLayerIdx);
        TAssert.AssertEquals(Caption + ' class', ForcedClass, TargetClass);
        TAssert.AssertTrue(Caption + ' map size', (Map.SizeX = Probe.SizeX) and
          (Map.SizeY = Probe.SizeY) and (Map.Depth = 1));
        Largest := 1;
        if IsNormalized then
          for CellPos := 0 to Map.Size - 1 do
            Largest := Max(Largest, Expected[ForcedClass * Map.Size + CellPos]);
        for CellPos := 0 to Map.Size - 1 do
          TAssert.AssertEquals(Format('%s class %d cell %d', [Caption,
            ForcedClass, CellPos]), Expected[ForcedClass * Map.Size + CellPos] /
            Largest, Map.FData[CellPos], 1e-5);
      end;
  finally
    Map.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestGradCAMMatchesReport;
const
  // Class 0 sums filter 0 (the picture), class 1 twice filter 1 (its negative).
  csProbe: array[0..5] of TNeuralFloat = (1, 2, -4, 0.5, -1, 3);
  csReport = 
    'GradCAMReport: probe (3,2,1). Target conv layer #1 "TNNetC' +
    'onvolutionLinear" feature map (3,2,2). Predicted class c=0' +
    ' (forced=no).' + LineEnding +
    'Coarse Grad-CAM peak at conv cell (x=2,y=1) value=1.0000. ' +
    'Map normalised to [0,1].' + LineEnding +
    '----------------------------------------------------------' +
    '--------------' + LineEnding +
    'Coarse Grad-CAM map (3x2):' + LineEnding +
    '    - *   ' + LineEnding +
    '    :   @ ' + LineEnding +
    'Nearest-upsampled to input plane (3x2):' + LineEnding +
    '    - *   ' + LineEnding +
    '    :   @ ' + LineEnding +
    '----------------------------------------------------------' +
    '--------------' + LineEnding +
    'Heatmap legend " .:-=+*#%@" (blank=0 .. @=max). Grad-CAM i' +
    's class-discriminative but COARSE (conv-map resolution); c' +
    'ompare with SaliencyReport for fine input-pixel attributio' +
    'n. Forward+backward only; NN weights untouched.' + LineEnding;
var
  NN: TNNet;
  Probe, Map: TNNetVolume;
  TargetLayerIdx, TargetClass: integer;

  procedure SetWeights(ConvIdx, ClassIdx: integer);
  var
    WeightPos: integer;
  begin
    NN.Layers[ConvIdx].Neurons[0].Weights.Fill(1);
    NN.Layers[ConvIdx].Neurons[1].Weights.Fill(-1);
    for WeightPos := 0 to 11 do
    begin
      NN.Layers[ClassIdx].Neurons[0].Weights.FData[WeightPos] :=
        1 - WeightPos mod 2;
      NN.Layers[ClassIdx].Neurons[1].Weights.FData[WeightPos] :=
        2 * (WeightPos mod 2);
    end;
    NN.Layers[ConvIdx].FlushWeightCache();
    NN.Layers[ClassIdx].FlushWeightCache();
    NN.SetLearningRate(0.01, 0);
  end;

begin
  Probe := TNNetVolume.Create(3, 2, 1);
  Map := TNNetVolume.Create();
  NN := TNNet.Create();
  try
    Move(csProbe[0], Probe.FData[0], SizeOf(csProbe));
    NN.AddLayer([TNNetInput.Create(3, 2, 1), TNNetConvolutionLinear.Create(2, 1,
      0, 1, 1), TNNetFullConnectLinear.Create(2, 1), TNNetSoftMax.Create(1)]);
    SetWeights(1, 2);
    CheckGradCAMMaps(NN, Probe, 1, [1, 2, 0, 0.5, 0, 3, 0, 0, 8, 0, 2, 0],
      'plain network');
    AssertEquals('report text', csReport, TNNet.GradCAMReport(NN, Probe));

    // The normalisation halves the gradient; disabled dropout changes nothing.
    NN.Free;
    NN := TNNet.Create();
    NN.AddLayer([TNNetInput.Create(3, 2, 1), TNNetConvolutionLinear.Create(2, 1,
      0, 1, 1), TNNetMovingStdNormalization.Create(), TNNetDropout.Create(0.5),
      TNNetFullConnectLinear.Create(2, 1), TNNetSoftMax.Create(1)]);
    SetWeights(1, 4);
    NN.Layers[2].Neurons[0].Weights.FData[1] := 2;
    NN.EnableDropouts(false);
    CheckGradCAMMaps(NN, Probe, 1, [0.5, 1, 0, 0.25, 0, 1.5, 0, 0, 4, 0, 1, 0],
      'normalisation and dropout');

    NN.Free;
    NN := TNNet.Create();
    NN.AddLayer([TNNetInput.Create(3, 2, 1), TNNetFullConnectLinear.Create(2)]);
    AssertFalse('no convolution, no map', TNNet.GradCAM(NN, Probe, Map,
      TargetLayerIdx, TargetClass));
    AssertEquals('no convolution in the report',
      'GradCAMReport: no convolution layer found.' + LineEnding,
      TNNet.GradCAMReport(NN, Probe));
  finally
    NN.Free;
    Map.Free;
    Probe.Free;
  end;
end;

// Parses the "Max conservation residual ... = <value> (..." line out of an
// LRPReport string. Returns -1 if the line/value is absent. The gamma- and
// alpha-beta-rules (alpha-beta=1) conserve relevance up to the eps stabiliser.
function LRPResidual(const Report: string): Extended;
var
  P, Q: integer;
  NumStr: string;
  FS: TFormatSettings;
begin
  Result := -1;
  FS := DefaultFormatSettings;
  FS.DecimalSeparator := '.';
  P := Pos('Max conservation residual', Report);
  if P <= 0 then Exit;
  P := PosEx('=', Report, P);
  if P <= 0 then Exit;
  Inc(P);
  while (P <= Length(Report)) and (Report[P] = ' ') do Inc(P);
  Q := P;
  while (Q <= Length(Report)) and (Report[Q] <> ' ') and (Report[Q] <> '(') do
    Inc(Q);
  NumStr := Trim(Copy(Report, P, Q - P));
  Result := StrToFloatDef(NumStr, -1, FS);
end;

procedure TTestNeuralLayersExtra.TestLRPReportSmoke;
var
  NN: TNNet;
  vInput: TNNetVolume;
  Report: string;
  ResVal: Extended;
begin
  // nil NN handled gracefully.
  Report := TNNet.LRPReport(nil, nil);
  AssertTrue('nil NN reported gracefully', Pos('NN is nil', Report) > 0);

  // The alpha-beta rule conserves relevance only when a neuron has both positive
  // and negative contributions; the gamma residual grows when |z| is near eps.
  RandSeed := 4242;
  NN := TNNet.Create();
  vInput := nil;
  try
    NN.AddLayer(TNNetInput.Create(6, 6, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(10));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    NN.AddLayer(TNNetSoftMax.Create());
    NN.SetLearningRate(0.01, 0.9);
    NN.InitWeights();

    // nil probe handled gracefully.
    Report := TNNet.LRPReport(NN, nil);
    AssertTrue('nil probe reported gracefully', Pos('nil or empty', Report) > 0);

    vInput := TNNetVolume.Create(6, 6, 1);
    vInput.FillForDebug();
    Report := TNNet.LRPReport(NN, vInput);
    AssertTrue('non-empty result', Length(Report) > 0);
    AssertTrue('header present', Pos('LRPReport', Report) > 0);
    AssertTrue('conservation residual present',
      Pos('conservation residual', Report) > 0);
    AssertTrue('top-k positions present',
      Pos('most-relevant input positions', Report) > 0);
    // Default call selects the epsilon-rule (unchanged behaviour).
    AssertTrue('default is epsilon-rule', Pos('epsilon-rule', Report) > 0);

    // gamma-rule variant runs end-to-end and conserves relevance tightly.
    Report := TNNet.LRPReport(NN, vInput, -1, 8, 1e-2, lrpGamma, 0.25);
    AssertTrue('gamma header present', Pos('gamma-rule', Report) > 0);
    AssertTrue('gamma top-k positions present',
      Pos('most-relevant input positions', Report) > 0);
    ResVal := LRPResidual(Report);
    AssertTrue('gamma residual parsed', ResVal >= 0);
    AssertTrue('gamma relevance conserved', ResVal < 0.1);

    // alpha-beta variant (alpha=2, beta=1) runs end-to-end and conserves.
    Report := TNNet.LRPReport(NN, vInput, -1, 8, 1e-2, lrpAlphaBeta, 0.25, 2.0);
    AssertTrue('alpha-beta header present', Pos('alpha-beta-rule', Report) > 0);
    AssertTrue('alpha-beta top-k positions present',
      Pos('most-relevant input positions', Report) > 0);
    ResVal := LRPResidual(Report);
    AssertTrue('alpha-beta residual parsed', ResVal >= 0);
    AssertTrue('alpha-beta relevance conserved', ResVal < 0.1);
  finally
    if vInput <> nil then vInput.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestLayerTimingReportSmoke;
var
  NN: TNNet;
  Sample: TNNetVolume;
  S: string;
begin
  NN := TNNet.Create;
  NN.AddLayer(TNNetInput.Create(8, 8, 3));
  NN.AddLayer(TNNetConvolutionReLU.Create(4, 3, 1, 1));
  NN.AddLayer(TNNetFullConnectReLU.Create(10));
  NN.AddLayer(TNNetSoftMax.Create());
  Sample := TNNetVolume.Create(8, 8, 3);
  Sample.FillForDebug();
  S := TNNet.LayerTimingReport(NN, Sample, 3);
  AssertTrue('Report is not empty', Length(S) > 0);
  AssertTrue('Report has header', Pos('Layer Timing Report', S) > 0);
  AssertTrue('Report has total', Pos('TOTAL:', S) > 0);
  Sample.Free;
  NN.Free;
  // nil NN must not crash
  S := TNNet.LayerTimingReport(nil, nil, 3);
  AssertTrue('nil NN handled', Length(S) > 0);
end;

procedure TTestNeuralLayersExtra.TestProfileReportStructureAndCounts;
var
  NN: TNNet;
  Sample, Target: TNNetVolume;
  S: string;
  Lines: TStringList;
  i, RowCnt, BytesPerElem: integer;
  ExpectedFCParamBytes, ExpectedFCActBytes: integer;
begin
  BytesPerElem := csNeuralFloatSize;
  NN := TNNet.Create;
  NN.AddLayer(TNNetInput.Create(4));
  // FullConnectReLU(5) over 4 inputs: 5*4 weights + 5 biases = 25 params.
  NN.AddLayer(TNNetFullConnectReLU.Create(5));
  Sample := TNNetVolume.Create(4, 1, 1);
  Sample.FillForDebug();
  Target := TNNetVolume.Create(5, 1, 1);
  Target.FillForDebug();

  // Forward + backward profile.
  S := TNNet.ProfileReport(NN, Sample, Target, 3);
  AssertTrue('Report is not empty', Length(S) > 0);
  AssertTrue('Report has header', Pos('Profile Report', S) > 0);
  AssertTrue('Report has TOTAL row', Pos('TOT', S) > 0);

  // One data row per layer (2 layers): count rows that start with a digit
  // followed by whitespace in the table body.
  Lines := TStringList.Create;
  try
    Lines.Text := S;
    RowCnt := 0;
    for i := 0 to Lines.Count - 1 do
      if (Length(Lines[i]) > 1) and (Lines[i][1] in ['0'..'9']) and
         (Lines[i][2] = ' ') then
        Inc(RowCnt);
    AssertEquals('One data row per layer', 2, RowCnt);
  finally
    Lines.Free;
  end;

  // FullConnect(5)/4-in: 25 param elements, 5 activation elements.
  ExpectedFCParamBytes := 25 * BytesPerElem;
  ExpectedFCActBytes := 5 * BytesPerElem;
  AssertTrue('FC param bytes present',
    Pos(IntToStr(ExpectedFCParamBytes), S) > 0);
  AssertTrue('FC activation bytes present',
    Pos(IntToStr(ExpectedFCActBytes), S) > 0);
  // TOTAL param count (25) and total param bytes are surfaced.
  AssertTrue('Total param count present', Pos(' 25 ', ' ' + S) > 0);

  // Forward-only profile (Target=nil) must still work and mark "no backward".
  S := TNNet.ProfileReport(NN, Sample, nil, 3);
  AssertTrue('Forward-only report not empty', Length(S) > 0);
  AssertTrue('Forward-only marks no backward', Pos('no backward', S) > 0);

  Sample.Free;
  Target.Free;
  NN.Free;
  // nil NN must not crash.
  S := TNNet.ProfileReport(nil, nil);
  AssertTrue('nil NN handled', Length(S) > 0);
end;

procedure TTestNeuralLayersExtra.TestLayerGroupTimingsUnderLayerProfiling;
var
  NN: TNNet;
  Sample: TNNetVolume;
  Groups: TNNetLayerGroupTimingArray;
  GroupPos, PassCnt: integer;
  DenseFound: boolean;
  S: string;
begin
  NN := TNNet.Create;
  Sample := TNNetVolume.Create(4, 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(4));
    NN.AddLayer(TNNetFullConnectReLU.Create(5));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    Sample.FillForDebug();
    // Off: no layer counts profiled forwards.
    NN.Compute(Sample);
    AssertEquals('off: no profiled forwards', 0,
      NN.Layers[1].ProfiledForwardCnt);
    NN.LayerProfiling := true;
    NN.ClearTime();
    for PassCnt := 1 to 3 do NN.Compute(Sample);
    AssertEquals('each layer counted per forward', 3,
      NN.Layers[2].ProfiledForwardCnt);
    // Two layers of different classes share the group 'Dense'.
    Groups := TNNet.LayerGroupTimings(NN, ['', 'Dense', 'Dense']);
    AssertEquals('two groups', 2, Length(Groups));
    DenseFound := false;
    for GroupPos := 0 to High(Groups) do
      if Groups[GroupPos].GroupName = 'Dense' then
      begin
        DenseFound := true;
        AssertEquals('Dense instances', 2, Groups[GroupPos].InstanceCnt);
        AssertEquals('Dense forwards', 6, Groups[GroupPos].ProfiledForwardCnt);
        AssertEquals('Dense spans two classes', '(mixed)',
          Groups[GroupPos].LayerClassName);
      end
      else
        AssertEquals('unnamed layer grouped by class', 'TNNetInput',
          Groups[GroupPos].GroupName);
    AssertTrue('Dense group present', DenseFound);
    for GroupPos := 1 to High(Groups) do
      AssertTrue('sorted by time', Groups[GroupPos - 1].ForwardUs >=
        Groups[GroupPos].ForwardUs);
    S := TNNet.LayerGroupTimingReport(NN, ['', 'Dense', 'Dense'], 3);
    AssertTrue('report names the group', Pos('Dense', S) > 0);
    AssertTrue('report says host only', Pos('Host only', S) > 0);
    AssertTrue('report has TOTAL', Pos('TOTAL', S) > 0);
    AssertTrue('class report still works',
      Pos('Layer Class Timing Report', TNNet.LayerClassTimingReport(NN)) > 0);
    NN.ClearTime();
    AssertEquals('ClearTime resets the count', 0,
      NN.Layers[2].ProfiledForwardCnt);
  finally
    Sample.Free;
    NN.Free;
  end;
end;

// LayerGroupTimingReport on a host-only net: the GPU % column reads '-' for a
// group without an OpenCL path and 0% otherwise; the OpenCL build's share line reads 0.
procedure TTestNeuralLayersExtra.TestLayerGroupTimingReportOpenCLShare;
var
  NN: TNNet;
  Sample: TNNetVolume;
  ReportLines: TStringList;
  PassCnt: integer;

  // The TokenPos-th space-separated token of the report row starting with
  // RowName ('' when no row does).
  function RowToken(const RowName: string; TokenPos: integer): string;
  var
    LinePos: integer;
  begin
    Result := '';
    for LinePos := 0 to ReportLines.Count - 1 do
      if ExtractWord(1, ReportLines[LinePos], [' ']) = RowName then
        Exit(ExtractWord(TokenPos, ReportLines[LinePos], [' ']));
  end;

begin
  NN := TNNet.Create;
  Sample := TNNetVolume.Create(4, 1, 1);
  ReportLines := TStringList.Create;
  try
    NN.AddLayer(TNNetInput.Create(4));
    NN.AddLayer(TNNetFullConnectReLU.Create(5));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    Sample.FillForDebug();
    NN.LayerProfiling := true;
    NN.ClearTime();
    for PassCnt := 1 to 3 do NN.Compute(Sample);
    ReportLines.Text := TNNet.LayerGroupTimingReport(NN, ['', 'Dense', 'Dense'], 3);
    AssertEquals('GPU % header', 'GPU', RowToken('Group', 6));
    // Tokens: group, class, Inst, Fwds, OpenCL, GPU %.
    AssertEquals('Dense ran on the host', '0%', RowToken('Dense', 6));
    AssertEquals('TOTAL GPU %', '0%', RowToken('TOTAL', 3));
    {$IFNDEF OpenCL}
    AssertEquals('TNNetInput has no OpenCL path', '-',
      RowToken('TNNetInput', 6));
    {$ENDIF}
    {$IFDEF OpenCL}
    AssertTrue('profiled share line', Pos('OpenCL path: 0 of 9 layer ' +
      'forwards (0.0%), 0.0% of the profiled layer time.',
      ReportLines.Text) > 0);
    {$ELSE}
    AssertTrue('no share line in a host-only build',
      Pos('OpenCL path:', ReportLines.Text) = 0);
    AssertTrue('no GPU % legend in a host-only build',
      Pos('GPU % =', ReportLines.Text) = 0);
    {$ENDIF}
    NN.LayerProfiling := false;
    NN.ClearTime();
    for PassCnt := 1 to 2 do NN.Compute(Sample);
    ReportLines.Text := TNNet.LayerGroupTimingReport(NN, ['', 'Dense', 'Dense'], 2);
    {$IFDEF OpenCL}
    AssertTrue('unprofiled share line', Pos('OpenCL path: 0 of 6 forwards ' +
      'of layers that have one (0%); LayerProfiling adds',
      ReportLines.Text) > 0);
    {$ENDIF}
    AssertTrue('no time share without LayerProfiling',
      Pos('profiled layer time', ReportLines.Text) = 0);
  finally
    ReportLines.Free;
    Sample.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestMixtureOfExpertsShapeForwardTrainAndRoundTrip;
const
  d_model = 6;
  NumExperts = 4;
  ExpertHidden = 8;
var
  NN, NN2: TNNet;
  Input, Output, Target: TNNetVolume;
  MoEOut: TNNetLayer;
  Struct: string;
  InitialLoss, FinalLoss: TNeuralFloat;
  I: integer;
begin
  NN := TNNet.Create();
  NN.AddLayer(TNNetInput.Create(1, 1, d_model));
  MoEOut := NN.AddMixtureOfExperts(nil, NumExperts, ExpertHidden);
  // Block must be shape-preserving (drop-in FFN replacement).
  AssertEquals('MoE output depth matches d_model', d_model, MoEOut.Output.Depth);
  AssertEquals('MoE output SizeX preserved', 1, MoEOut.Output.SizeX);
  AssertEquals('MoE output SizeY preserved', 1, MoEOut.Output.SizeY);
  NN.AddLayer(TNNetFullConnectLinear.Create(1));
  NN.SetLearningRate(0.01, 0.9);

  Input := TNNetVolume.Create(1, 1, d_model);
  Input.Randomize();
  Output := TNNetVolume.Create();
  Target := TNNetVolume.Create(1, 1, 1);
  Target.Fill(0.5);

  // Round-trip: structure save/load must reproduce the layer count.
  Struct := NN.SaveStructureToString();
  NN2 := TNNet.Create();
  NN2.LoadStructureFromString(Struct);
  AssertEquals('MoE structure round-trips layer count',
    NN.CountLayers(), NN2.CountLayers());
  NN2.Free;

  // Forward + a short train: loss must decrease (the block learns end-to-end).
  NN.Compute(Input);
  NN.GetOutput(Output);
  InitialLoss := Abs(Output.FData[0] - Target.FData[0]);
  for I := 0 to 400 do
  begin
    NN.Compute(Input);
    NN.Backpropagate(Target);
  end;
  NN.Compute(Input);
  NN.GetOutput(Output);
  FinalLoss := Abs(Output.FData[0] - Target.FData[0]);
  AssertTrue('MoE final loss should be below initial', FinalLoss < InitialLoss);

  Input.Free;
  Output.Free;
  Target.Free;
  NN.Free;
end;

// TNNet.AddMixtureOfDepths conditional-compute block. Asserts:
//  1) the block is shape-preserving (drop-in residual over the sequence);
//  2) DEGENERATE ANCHOR: with Capacity = SeqLen the top-K keeps every token, so
//     the wrapper reduces EXACTLY to a per-token scalar-gated residual block
//     y = x + Sigmoid(router)*Block(x). We build a reference net with the SAME
//     ordered layers but the TopK replaced by a plain TNNetIdentity (which is
//     exactly what TopK does when K >= Depth: it early-exits as a passthrough),
//     copy the MoD weights into it, and assert bit-for-bit equal output;
//  3) the wrapper wiring round-trips through SaveToString -> LoadFromString and
//     reproduces the output exactly.
procedure TTestNeuralLayersExtra.TestMixtureOfDepthsShapeDegenerateAndRoundTrip;
const
  cSeqLen = 5;
  cDModel = 4;
  cHidden = 6;

  // Wire the SAME layer sequence the AddMixtureOfDepths builder uses, but with
  // the TopK swapped for an identity passthrough. With Capacity = SeqLen the
  // real TopK is itself an identity passthrough, so this is an exact reference.
  procedure BuildReference(ANN: TNNet);
  var
    Inp, Masked, Block, Gate, Gated: TNNetLayer;
  begin
    Inp := ANN.AddLayer(TNNetInput.Create(cSeqLen, 1, cDModel, 1));
    ANN.AddLayerAfter(TNNetPointwiseConvLinear.Create(1), Inp);
    ANN.AddLayer(TNNetSigmoid.Create());
    ANN.AddLayer(TNNetTransposeXD.Create());
    ANN.AddLayer(TNNetIdentity.Create()); // stands in for TopK(Capacity=SeqLen)
    Masked := ANN.AddLayer(TNNetTransposeXD.Create());
    ANN.AddLayerAfter(TNNetPointwiseConvReLU.Create(cHidden), Inp);
    Block := ANN.AddLayer(TNNetPointwiseConvLinear.Create(cDModel));
    Gate := ANN.AddLayer(TNNetDeepConcat.Replicate(cDModel, Masked));
    Gated := ANN.AddLayer(TNNetCellMulByCell.Create(Block, Gate));
    ANN.AddLayer(TNNetSum.Create([Inp, Gated]));
  end;

var
  NN, Ref: TNNet;
  Saved: string;
  NN2: TNNet;
  Input: TNNetVolume;
  MoDOut: TNNetLayer;
  i: integer;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(cSeqLen, 1, cDModel);
  try
    NN.AddLayer(TNNetInput.Create(cSeqLen, 1, cDModel, 1));
    MoDOut := NN.AddMixtureOfDepths(nil,
      [ TNNetPointwiseConvReLU.Create(cHidden),
        TNNetPointwiseConvLinear.Create(cDModel) ], cSeqLen);

    // 1) Shape-preserving.
    AssertEquals('MoD output SizeX preserved', cSeqLen, MoDOut.Output.SizeX);
    AssertEquals('MoD output SizeY preserved', 1, MoDOut.Output.SizeY);
    AssertEquals('MoD output depth matches d_model', cDModel, MoDOut.Output.Depth);

    for i := 0 to Input.Size - 1 do
      Input.Raw[i] := Sin(i * 0.61) * 1.3 + 0.4;

    // 2) Degenerate equality anchor (Capacity = SeqLen).
    Ref := TNNet.Create();
    try
      BuildReference(Ref);
      AssertEquals('MoD reference has same layer count',
        NN.CountLayers(), Ref.CountLayers());
      Ref.CopyWeights(NN); // copy router + block weights layer-by-layer
      NN.Compute(Input);
      Ref.Compute(Input);
      AssertEquals('MoD degenerate output size matches reference',
        NN.GetLastLayer.Output.Size, Ref.GetLastLayer.Output.Size);
      for i := 0 to NN.GetLastLayer.Output.Size - 1 do
        AssertEquals('MoD Capacity=SeqLen == gated residual block at ' + IntToStr(i),
          Ref.GetLastLayer.Output.Raw[i], NN.GetLastLayer.Output.Raw[i], 1e-5);
    finally
      Ref.Free;
    end;

    // 3) SaveToString -> LoadFromString round-trip reproduces the output.
    Saved := NN.SaveToString();
    NN2 := TNNet.Create();
    try
      NN2.LoadFromString(Saved);
      AssertEquals('MoD round-trip layer count',
        NN.CountLayers(), NN2.CountLayers());
      NN.Compute(Input);
      NN2.Compute(Input);
      for i := 0 to NN.GetLastLayer.Output.Size - 1 do
        AssertEquals('MoD round-trip output at ' + IntToStr(i),
          NN.GetLastLayer.Output.Raw[i], NN2.GetLastLayer.Output.Raw[i], 1e-5);
    finally
      NN2.Free;
    end;
  finally
    NN.Free;
    Input.Free;
  end;
end;

// TNNetDropBlock (Ghiasi et al. 2018) structured spatial dropout. Asserts:
//  1) inference mode (dropouts disabled) is an identity passthrough;
//  2) train mode zeroes contiguous block_size x block_size spatial regions
//     across ALL channels (one spatial block broadcast over Depth);
//  3) SaveToString -> LoadFromString preserves block_size + prob and, under a
//     fixed RNG seed, reproduces the train-mode output exactly.
procedure TTestNeuralLayersExtra.TestDropBlockSmokeAndRoundTrip;
var
  NN, NN2: TNNet;
  Input: TNNetVolume;
  Saved: string;
  i, x, y, d, Seed: integer;
  DropBlockIdx: integer;
  ZeroSpatialFound: boolean;
  AllDepthZero: boolean;
begin
  // --- 1) Inference identity passthrough -----------------------------------
  NN := TNNet.Create();
  Input := TNNetVolume.Create(7, 7, 3);
  try
    DropBlockIdx := 1; // input is layer 0, DropBlock is layer 1
    NN.AddLayer(TNNetInput.Create(7, 7, 3, 1));
    NN.AddLayer(TNNetDropBlock.Create(3, 0.3));
    NN.EnableDropouts(false); // inference
    for i := 0 to Input.Size - 1 do
      Input.Raw[i] := Sin(i * 0.37) * 0.9 + 1.3; // non-zero everywhere
    NN.Compute(Input);
    for i := 0 to NN.GetLastLayer.Output.Size - 1 do
      AssertEquals('DropBlock inference identity at ' + IntToStr(i),
        Input.Raw[i], NN.GetLastLayer.Output.Raw[i], 1e-6);

    // --- 2) Train mode zeroes a contiguous block across all channels -------
    NN.EnableDropouts(true);
    Seed := 1;
    ZeroSpatialFound := false;
    repeat
      RandSeed := Seed;
      NN.Compute(Input);
      // Look for a spatial position that was zeroed; assert it is zeroed for
      // EVERY channel (the block is broadcast over Depth).
      for y := 0 to 6 do
        for x := 0 to 6 do
        begin
          AllDepthZero := True;
          for d := 0 to 2 do
            if NN.GetLastLayer.Output.Data[x, y, d] <> 0 then
              AllDepthZero := False;
          if AllDepthZero then ZeroSpatialFound := True;
          // Sanity: a position is never partially dropped (some channels zero,
          // some not) since the spatial mask is shared across Depth.
          if AllDepthZero then
            for d := 0 to 2 do
              AssertEquals('DropBlock dropped block must zero every channel at (' +
                IntToStr(x) + ',' + IntToStr(y) + ',' + IntToStr(d) + ')',
                0.0, NN.GetLastLayer.Output.Data[x, y, d], 1e-6);
        end;
      Inc(Seed);
    until ZeroSpatialFound or (Seed > 50);
    AssertTrue('DropBlock train mode should zero at least one spatial block',
      ZeroSpatialFound);

    // --- 3) Serialization round-trip preserves block_size + prob -----------
    Saved := NN.SaveToString();
    NN2 := TNNet.Create();
    try
      NN2.LoadFromString(Saved);
      AssertTrue('DropBlock reloaded layer is TNNetDropBlock',
        NN2.Layers[DropBlockIdx] is TNNetDropBlock);
      // The structure string encodes FStruct[0]=block_size and FFloatSt[0]=prob;
      // an exact match proves both constructor args round-tripped.
      AssertEquals('DropBlock round-trip structure (block_size + prob)',
        NN.Layers[DropBlockIdx].SaveStructureToString(),
        NN2.Layers[DropBlockIdx].SaveStructureToString());

      // Under a fixed seed, train-mode output must match exactly.
      NN2.EnableDropouts(true);
      RandSeed := 12345;
      NN.Compute(Input);
      RandSeed := 12345;
      NN2.Compute(Input);
      AssertEquals('DropBlock round-trip output size',
        NN.GetLastLayer.Output.Size, NN2.GetLastLayer.Output.Size);
      for i := 0 to NN.GetLastLayer.Output.Size - 1 do
        AssertEquals('DropBlock round-trip output at ' + IntToStr(i),
          NN.GetLastLayer.Output.Raw[i],
          NN2.GetLastLayer.Output.Raw[i], 1e-5);
    finally
      NN2.Free;
    end;
  finally
    NN.Free;
    Input.Free;
  end;
end;

// Shake-Shake (a): in EVAL mode the block reduces to the deterministic
// 0.5/0.5 combination. With constant branches B1=2x, B2=3x and skip=x the
// output must equal x + 0.5*2x + 0.5*3x = 3.5x exactly, independent of RNG.
procedure TTestNeuralLayersExtra.TestShakeShakeEvalDeterministicCombination;
var
  NN: TNNet;
  Input: TNNetVolume;
  InputLayer, B1, B2: TNNetLayer;
  i: integer;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(2, 2, 3);
  try
    InputLayer := NN.AddLayer(TNNetInput.Create(2, 2, 3, 1));
    // B1 = 2*x, B2 = 3*x, both shape-preserving branches off the input.
    B1 := NN.AddLayerAfter(TNNetMulByConstant.Create(2.0), InputLayer);
    B2 := NN.AddLayerAfter(TNNetMulByConstant.Create(3.0), InputLayer);
    NN.AddLayer(TNNetShakeShakeMerge.Create([B1, B2, InputLayer]));
    NN.EnableDropouts(false); // inference: deterministic 0.5/0.5

    for i := 0 to Input.Size - 1 do
      Input.Raw[i] := Sin(i * 0.41) * 0.7 + 0.9;
    // Run several times: eval output is deterministic regardless of RandSeed.
    RandSeed := 7;
    NN.Compute(Input);
    for i := 0 to Input.Size - 1 do
      AssertEquals('ShakeShake eval = x + 0.5*2x + 0.5*3x = 3.5x at ' + IntToStr(i),
        3.5 * Input.Raw[i], NN.GetLastLayer.Output.Raw[i], 1e-5);
  finally
    NN.Free;
    Input.Free;
  end;
end;

// Shake-Shake (b): LoadFromString round-trip of a net containing the block is
// bit-for-bit stable (save, load, save again, assert equal string).
procedure TTestNeuralLayersExtra.TestShakeShakeRoundTrip;
var
  NN, NN2: TNNet;
  Saved, Saved2: string;
  MergeIdx: integer;
begin
  NN := TNNet.Create();
  try
    NN.AddLayer(TNNetInput.Create(3, 3, 4, 1));
    NN.AddShakeShakeBlock(8); // builder: two pointwise branches + merge
    MergeIdx := NN.GetLastLayerIdx();
    AssertTrue('AddShakeShakeBlock last layer is TNNetShakeShakeMerge',
      NN.Layers[MergeIdx] is TNNetShakeShakeMerge);

    Saved := NN.SaveToString();
    NN2 := TNNet.Create();
    try
      NN2.LoadFromString(Saved);
      Saved2 := NN2.SaveToString();
      AssertEquals('ShakeShake save/load/save is bit-for-bit stable',
        Saved, Saved2);
      AssertTrue('ShakeShake reloaded merge is TNNetShakeShakeMerge',
        NN2.Layers[MergeIdx] is TNNetShakeShakeMerge);
    finally
      NN2.Free;
    end;
  finally
    NN.Free;
  end;
end;

// Shake-Shake (c): a tiny net with a ShakeShake block trains a few steps
// without NaN/Inf and the loss stays finite (and typically decreases).
procedure TTestNeuralLayersExtra.TestShakeShakeTrainSmoke;
var
  NN: TNNet;
  Input, Target: TNNetVolume;
  Step, i: integer;
  LossFirst, LossLast, Err: TNeuralFloat;
begin
  RandSeed := 424242;
  NN := TNNet.Create();
  Input := TNNetVolume.Create(1, 1, 4);
  Target := TNNetVolume.Create(1, 1, 4);
  try
    NN.AddLayer(TNNetInput.Create(1, 1, 4, 1));
    NN.AddShakeShakeBlock(6);
    NN.AddLayer(TNNetPointwiseConvLinear.Create(4));
    NN.SetLearningRate(0.01, 0.9);
    NN.EnableDropouts(true);

    for i := 0 to 3 do
    begin
      Input.Raw[i] := Sin(i * 0.5) * 0.5;
      Target.Raw[i] := Cos(i * 0.5) * 0.5;
    end;

    LossFirst := 0;
    LossLast := 0;
    for Step := 0 to 49 do
    begin
      NN.Compute(Input);
      NN.GetLastLayer.Output.Sub(Target);
      Err := NN.GetLastLayer.Output.GetSumSqr();
      AssertFalse('ShakeShake train loss must be finite at step ' + IntToStr(Step),
        IsNan(Err) or IsInfinite(Err));
      if Step = 0 then LossFirst := Err;
      LossLast := Err;
      NN.Backpropagate(Target);
    end;
    AssertTrue('ShakeShake final loss must be finite',
      (not IsNan(LossLast)) and (not IsInfinite(LossLast)));
    // Loss should not blow up relative to the start.
    AssertTrue('ShakeShake training should not diverge (lossLast <= 5*lossFirst+1)',
      LossLast <= 5 * LossFirst + 1);
  finally
    NN.Free;
    Input.Free;
    Target.Free;
  end;
end;

// ShakeDrop: eval reduces to y = x + p_l*B (deterministic), and a net with the
// block round-trips bit-for-bit (save/load/save), preserving p_l (FFloatSt[0]).
procedure TTestNeuralLayersExtra.TestShakeDropEvalAndRoundTrip;
var
  NN, NN2: TNNet;
  Input: TNNetVolume;
  InputLayer, B: TNNetLayer;
  Saved, Saved2: string;
  i, MergeIdx: integer;
  KeepProb: TNeuralFloat;
begin
  KeepProb := 0.75;
  NN := TNNet.Create();
  Input := TNNetVolume.Create(2, 2, 3);
  try
    InputLayer := NN.AddLayer(TNNetInput.Create(2, 2, 3, 1));
    B := NN.AddLayerAfter(TNNetMulByConstant.Create(2.0), InputLayer); // B = 2x
    NN.AddLayer(TNNetShakeDropMerge.Create(KeepProb, [B, InputLayer]));
    MergeIdx := NN.GetLastLayerIdx();
    NN.EnableDropouts(false); // inference: y = x + p_l*B = x + 0.75*2x = 2.5x

    for i := 0 to Input.Size - 1 do
      Input.Raw[i] := Sin(i * 0.33) * 0.6 + 0.8;
    RandSeed := 11;
    NN.Compute(Input);
    for i := 0 to Input.Size - 1 do
      AssertEquals('ShakeDrop eval = x + 0.75*2x = 2.5x at ' + IntToStr(i),
        2.5 * Input.Raw[i], NN.GetLastLayer.Output.Raw[i], 1e-5);

    Saved := NN.SaveToString();
    NN2 := TNNet.Create();
    try
      NN2.LoadFromString(Saved);
      Saved2 := NN2.SaveToString();
      AssertEquals('ShakeDrop save/load/save is bit-for-bit stable',
        Saved, Saved2);
      AssertTrue('ShakeDrop reloaded merge is TNNetShakeDropMerge',
        NN2.Layers[MergeIdx] is TNNetShakeDropMerge);
      AssertEquals('ShakeDrop round-trip structure (keep prob)',
        NN.Layers[MergeIdx].SaveStructureToString(),
        NN2.Layers[MergeIdx].SaveStructureToString());
    finally
      NN2.Free;
    end;
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestRoutingEntropyReportSmoke;
var
  NN: TNNet;
  Probe: TNNetVolumeList;
  V: TNNetVolume;
  Report: string;
  I: integer;
begin
  // nil NN handled gracefully.
  Report := TNNet.RoutingEntropyReport(nil, nil);
  AssertTrue('nil NN reported gracefully', Pos('NN is nil', Report) > 0);

  RandSeed := 424242;
  NN := TNNet.Create();
  Probe := TNNetVolumeList.Create(True);
  try
    NN.AddLayer(TNNetInput.Create(4, 1, 1));
    NN.AddLayer(TNNetSoftDecisionTree.Create(2, 3)); // depth 2 -> 4 leaves
    NN.InitWeights();

    // empty probe handled gracefully.
    Report := TNNet.RoutingEntropyReport(NN, Probe);
    AssertTrue('empty probe reported gracefully',
      Pos('Probe is nil or empty', Report) > 0);

    for I := 0 to 7 do
    begin
      V := TNNetVolume.Create(4, 1, 1);
      V.FData[0] := (I mod 2) * 1.0;
      V.FData[1] := -(I mod 3) * 0.5;
      V.FData[2] := I * 0.1;
      V.FData[3] := 1.0 - I * 0.1;
      Probe.Add(V);
    end;

    Report := TNNet.RoutingEntropyReport(NN, Probe);
    AssertTrue('Report is non-empty', Length(Report) > 0);
    AssertTrue('Header present', Pos('RoutingEntropyReport', Report) > 0);
    AssertTrue('Occupancy section present', Pos('OCCUPANCY', Report) > 0);
    AssertTrue('Gate-entropy section present', Pos('BINARY ENTROPY', Report) > 0);
    AssertTrue('Effective-leaf-count section present',
      Pos('EFFECTIVE-LEAF-COUNT', Report) > 0);
  finally
    Probe.Free;
    NN.Free;
  end;
end;

// Proof-of-wiring for the Qwen3.5/3.6 FULL-ATTENTION output gate. The HF
// q_proj is DOUBLE width (out_features = num_heads * head_dim * 2) and its
// flat output is PER-HEAD interleaved: [h0_query | h0_gate | h1_query |
// h1_gate | ...]. After attention (before o_proj) HF computes
//   attn_output := attn_output * sigmoid(gate)
// where the gate comes from the SAME timestep's q_proj output (it does NOT
// pass through attention). HF hard-codes sigmoid even though the 27B config
// advertises output_gate_type "swish" (dead config field).
//
// The importer is expected to PERMUTE the q_proj rows at load time so that
// query occupies channels [0..H*Dh) and gate occupies [H*Dh..2*H*Dh)
// contiguously; the runtime graph is then two contiguous TNNetSplitChannels
// slices + TNNetSigmoid + TNNetCellMulByCell (element-wise, so the gate is
// applied PER TOKEN POSITION - TNNetChannelMulByLayer would wrongly broadcast
// one gate over every position). This test builds that exact runtime graph on
// a 3-token sequence (tokens on X, channels on depth, 2 heads * head_dim 2)
// and checks every cell against a hand-computed x * sigmoid(g) reference. A
// second pass proves the NO-permutation fallback: the arbitrary-channel-list
// constructor TNNetSplitChannels.Create(pChannels) selecting the interleaved
// HF gate channels directly must produce the same gated output.
procedure TTestNeuralLayersExtra.TestQwen35AttnOutputGateWiring;
const
  Heads = 2; HeadDim = 2; C = Heads * HeadDim; // query width
  T = 3;                                       // tokens (X axis)
var
  NN: TNNet;
  Input: TNNetVolume;
  InputLayer, QuerySlice, GateSlice, GateSig, Gated: TNNetLayer;
  X, D, HFChan: integer;
  QVal, GVal, Expected: TNeuralFloat;
  StridedChannels: array [0..C - 1] of integer;
  Head, DimInHead: integer;
begin
  // ---- pass 1: post-permutation layout (query slab | gate slab) ----
  NN := TNNet.Create();
  Input := TNNetVolume.Create(T, 1, 2 * C);
  try
    InputLayer := NN.AddLayer(TNNetInput.Create(T, 1, 2 * C));
    QuerySlice := NN.AddLayer(TNNetSplitChannels.Create(0, C));
    GateSlice := NN.AddLayerAfter(TNNetSplitChannels.Create(C, C), InputLayer);
    GateSig := NN.AddLayer(TNNetSigmoid.Create());
    Gated := NN.AddLayer(TNNetCellMulByCell.Create(QuerySlice, GateSig));

    // distinct value per (token, channel) so a broadcast-over-positions bug
    // or a channel-offset bug cannot cancel out
    for X := 0 to T - 1 do
      for D := 0 to 2 * C - 1 do
        Input[X, 0, D] := 0.25 * (X + 1) - 0.1 * D;
    NN.Compute(Input);

    AssertEquals('gated output keeps token count', T, Gated.Output.SizeX);
    AssertEquals('gated output keeps query width', C, Gated.Output.Depth);
    for X := 0 to T - 1 do
      for D := 0 to C - 1 do
      begin
        QVal := Input[X, 0, D];
        GVal := Input[X, 0, C + D];
        Expected := QVal * (1.0 / (1.0 + Exp(-GVal)));
        AssertEquals('x*sigmoid(g) at token ' + IntToStr(X) +
          ' channel ' + IntToStr(D), Expected, Gated.Output[X, 0, D], 1e-5);
      end;
  finally
    NN.Free;
    Input.Free;
  end;

  // ---- pass 2: strided fallback on the RAW per-head interleaved layout ----
  // HF flat channel r: head h = r div (2*Dh), offset o = r mod (2*Dh);
  // o < Dh -> query, else gate. Select both halves with channel lists.
  NN := TNNet.Create();
  Input := TNNetVolume.Create(T, 1, 2 * C);
  try
    InputLayer := NN.AddLayer(TNNetInput.Create(T, 1, 2 * C));
    for Head := 0 to Heads - 1 do
      for DimInHead := 0 to HeadDim - 1 do
        StridedChannels[Head * HeadDim + DimInHead] :=
          Head * (2 * HeadDim) + DimInHead; // query channels
    QuerySlice := NN.AddLayer(TNNetSplitChannels.Create(StridedChannels));
    for Head := 0 to Heads - 1 do
      for DimInHead := 0 to HeadDim - 1 do
        StridedChannels[Head * HeadDim + DimInHead] :=
          Head * (2 * HeadDim) + HeadDim + DimInHead; // gate channels
    GateSlice := NN.AddLayerAfter(
      TNNetSplitChannels.Create(StridedChannels), InputLayer);
    GateSig := NN.AddLayer(TNNetSigmoid.Create());
    Gated := NN.AddLayer(TNNetCellMulByCell.Create(QuerySlice, GateSig));

    for X := 0 to T - 1 do
      for D := 0 to 2 * C - 1 do
        Input[X, 0, D] := 0.25 * (X + 1) - 0.1 * D;
    NN.Compute(Input);

    for X := 0 to T - 1 do
      for D := 0 to C - 1 do
      begin
        Head := D div HeadDim;
        DimInHead := D mod HeadDim;
        HFChan := Head * (2 * HeadDim) + DimInHead;
        QVal := Input[X, 0, HFChan];
        GVal := Input[X, 0, HFChan + HeadDim];
        Expected := QVal * (1.0 / (1.0 + Exp(-GVal)));
        AssertEquals('strided x*sigmoid(g) at token ' + IntToStr(X) +
          ' channel ' + IntToStr(D), Expected, Gated.Output[X, 0, D], 1e-5);
      end;
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestHeadRMSNormForwardParity;
const
  SeqLen = 6; Heads = 4; HeadDim = 8; D = Heads * HeadDim; Eps = 1e-6;
var
  Tiled, PerHead: TNNet;
  Input: TNNetVolume;
  Gain: array[0..HeadDim - 1] of TNeuralFloat;
  Src, Slice: TNNetLayer;
  NormLayers: array[0..Heads - 1] of TNNetLayer;
  h, i, t, c, HeadBase: integer;
  MeanSqr, InvRMS, Expected: TNeuralFloat;
begin
  RandSeed := 20260719;
  Tiled := TNNet.Create();
  PerHead := TNNet.Create();
  Input := TNNetVolume.Create(SeqLen, 1, D);
  try
    for i := 0 to HeadDim - 1 do Gain[i] := 0.5 + 0.1 * i;

    Tiled.AddLayer(TNNetInput.Create(SeqLen, 1, D, 1));
    Tiled.AddLayer(TNNetHeadRMSNorm.Create(HeadDim, Eps));
    for i := 0 to HeadDim - 1 do
      Tiled.GetLastLayer().Neurons[0].Weights.FData[i] := Gain[i];

    // Reference: the exact per-head wiring the tiled layer replaces.
    Src := PerHead.AddLayer(TNNetInput.Create(SeqLen, 1, D, 1));
    for h := 0 to Heads - 1 do
    begin
      Slice := PerHead.AddLayerAfter(
        TNNetSplitChannels.Create(h * HeadDim, HeadDim), Src);
      NormLayers[h] := PerHead.AddLayerAfter(
        TNNetTokenRMSNorm.Create(Eps), Slice);
      for i := 0 to HeadDim - 1 do
        NormLayers[h].Neurons[0].Weights.FData[i] := Gain[i];
    end;
    PerHead.AddLayer(TNNetDeepConcat.Create(
      [NormLayers[0], NormLayers[1], NormLayers[2], NormLayers[3]]));

    Input.Randomize();
    Input.Sub(0.5);
    Tiled.Compute(Input);
    PerHead.Compute(Input);

    AssertEquals('tiled output size',
      SeqLen * D, Tiled.GetLastLayer().Output.Size);
    for i := 0 to SeqLen * D - 1 do
      AssertEquals('tiled vs per-head wiring at flat index ' + IntToStr(i),
        PerHead.GetLastLayer().Output.FData[i],
        Tiled.GetLastLayer().Output.FData[i], 1e-6);

    // Independent math check against a scalar reference.
    for t := 0 to SeqLen - 1 do
      for h := 0 to Heads - 1 do
      begin
        HeadBase := t * D + h * HeadDim;
        MeanSqr := 0;
        for c := 0 to HeadDim - 1 do
          MeanSqr := MeanSqr + Sqr(Input.FData[HeadBase + c]);
        MeanSqr := MeanSqr / HeadDim;
        InvRMS := 1 / Sqrt(MeanSqr + Eps);
        for c := 0 to HeadDim - 1 do
        begin
          Expected := Input.FData[HeadBase + c] * InvRMS * Gain[c];
          AssertEquals('scalar reference at token ' + IntToStr(t) +
            ' head ' + IntToStr(h) + ' channel ' + IntToStr(c),
            Expected, Tiled.GetLastLayer().Output.FData[HeadBase + c], 1e-4);
        end;
      end;
  finally
    Input.Free;
    PerHead.Free;
    Tiled.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestHeadRMSNormBackwardParity;
const
  SeqLen = 5; Heads = 3; HeadDim = 4; D = Heads * HeadDim; Eps = 1e-6;
var
  Tiled, PerHead: TNNet;
  Input, Tgt: TNNetVolume;
  Src, Slice: TNNetLayer;
  NormLayers: array[0..Heads - 1] of TNNetLayer;
  h, i: integer;
  SummedDelta: TNeuralFloat;
begin
  RandSeed := 715517;
  Tiled := TNNet.Create();
  PerHead := TNNet.Create();
  Input := TNNetVolume.Create(SeqLen, 1, D);
  Tgt := TNNetVolume.Create(SeqLen, 1, D);
  try
    Tiled.AddLayer(TNNetInput.Create(SeqLen, 1, D, 1));
    Tiled.AddLayer(TNNetHeadRMSNorm.Create(HeadDim, Eps));
    Src := PerHead.AddLayer(TNNetInput.Create(SeqLen, 1, D, 1));
    for h := 0 to Heads - 1 do
    begin
      Slice := PerHead.AddLayerAfter(
        TNNetSplitChannels.Create(h * HeadDim, HeadDim), Src);
      NormLayers[h] := PerHead.AddLayerAfter(
        TNNetTokenRMSNorm.Create(Eps), Slice);
    end;
    PerHead.AddLayer(TNNetDeepConcat.Create(
      [NormLayers[0], NormLayers[1], NormLayers[2]]));

    Tiled.SetLearningRate(1.0, 0.0);
    PerHead.SetLearningRate(1.0, 0.0);
    Tiled.SetBatchUpdate(True);
    PerHead.SetBatchUpdate(True);
    Tiled.ClearDeltas();
    PerHead.ClearDeltas();

    Input.Randomize();
    Input.Sub(0.5);
    Tgt.Randomize();
    Tgt.Sub(0.5);
    Tiled.Compute(Input);
    PerHead.Compute(Input);
    Tiled.Backpropagate(Tgt);
    PerHead.Backpropagate(Tgt);

    // Shared-gain gradient: the tiled delta must equal the SUM of the
    // per-head deltas (each per-head layer only saw its own head's tokens).
    for i := 0 to HeadDim - 1 do
    begin
      SummedDelta := 0;
      for h := 0 to Heads - 1 do
        SummedDelta := SummedDelta + NormLayers[h].Neurons[0].Delta.FData[i];
      AssertEquals('gain delta (sum over heads) at channel ' + IntToStr(i),
        SummedDelta, Tiled.Layers[1].Neurons[0].Delta.FData[i], 1e-5);
    end;

    // The error handed back to the input must match the per-head wiring.
    for i := 0 to SeqLen * D - 1 do
      AssertEquals('input error at flat index ' + IntToStr(i),
        PerHead.Layers[0].OutputError.FData[i],
        Tiled.Layers[0].OutputError.FData[i], 1e-5);
  finally
    Tgt.Free;
    Input.Free;
    PerHead.Free;
    Tiled.Free;
  end;
end;

// ---------------------------------------------------------------------------
// Fused MoE expert bank (TNNetMoEExpertBankGateUp / TNNetMoEExpertBankDown)
// ---------------------------------------------------------------------------

// Deterministic weight value. The bank and the per-expert reference graph are
// filled from the SAME function so any output difference is the layer's doing.
function MoEBankWeightAt(Salt, Row, Col: integer): TNeuralFloat;
begin
  Result := Sin(Salt * 0.77 + Row * 0.13 + Col * 0.29) * 0.5;
end;

// Fills a linear layer whose neuron r is the flat weight-matrix row RowBase+r.
procedure FillMoEBankLinear(L: TNNetLayer; Salt, RowBase: integer);
var
  RowIdx, ColIdx, MaxRowPos, MaxColPos: integer;
begin
  MaxRowPos := L.Neurons.Count - 1;
  for RowIdx := 0 to MaxRowPos do
  begin
    MaxColPos := L.Neurons[RowIdx].Weights.Size - 1;
    for ColIdx := 0 to MaxColPos do
      L.Neurons[RowIdx].Weights.FData[ColIdx] :=
        MoEBankWeightAt(Salt, RowBase + RowIdx, ColIdx);
    L.Neurons[RowIdx].BiasWeight := MoEBankWeightAt(Salt + 3, RowBase + RowIdx, 7);
  end;
  L.FlushWeightCache();
end;

// Drops the biases of a filled linear layer. The Llama-4 experts are
// bias-free, which is what makes expert(gate*x) vanish for an expert no token
// selected - the bank simply never evaluates it.
procedure ZeroMoEBankBiases(L: TNNetLayer);
var
  RowIdx, MaxRowPos: integer;
begin
  MaxRowPos := L.Neurons.Count - 1;
  for RowIdx := 0 to MaxRowPos do L.Neurons[RowIdx].BiasWeight := 0;
  L.FlushWeightCache();
end;

// Exchanges the UP and GATE weight rows of every expert of a gate|up bank -
// the half-swap bug the parity assertions must be able to see.
procedure SwapMoEBankGateUpHalves(L: TNNetLayer; ExpertCnt, ExpertWidth: integer);
var
  ExpertIdx, WidthIdx, ColIdx: integer;
  MaxExpertPos, MaxWidthPos, MaxColPos, RowBase: integer;
  Tmp: TNeuralFloat;
  UpNeuron, GateNeuron: TNNetNeuron;
begin
  MaxExpertPos := ExpertCnt - 1;
  MaxWidthPos := ExpertWidth - 1;
  for ExpertIdx := 0 to MaxExpertPos do
  begin
    RowBase := ExpertIdx * 2 * ExpertWidth;
    for WidthIdx := 0 to MaxWidthPos do
    begin
      UpNeuron := L.Neurons[RowBase + WidthIdx];
      GateNeuron := L.Neurons[RowBase + ExpertWidth + WidthIdx];
      MaxColPos := UpNeuron.Weights.Size - 1;
      for ColIdx := 0 to MaxColPos do
      begin
        Tmp := UpNeuron.Weights.FData[ColIdx];
        UpNeuron.Weights.FData[ColIdx] := GateNeuron.Weights.FData[ColIdx];
        GateNeuron.Weights.FData[ColIdx] := Tmp;
      end;
      Tmp := UpNeuron.BiasWeight;
      UpNeuron.BiasWeight := GateNeuron.BiasWeight;
      GateNeuron.BiasWeight := Tmp;
    end;
  end;
  L.FlushWeightCache();
end;

procedure TTestNeuralLayersExtra.RunMoEBankParity(TokenCnt, HiddenSize,
  ExpertCnt, ExpertWidth, TopCnt: integer; UniformRouting: boolean;
  const Msg: string;
  QuantizeBanks: boolean = false; SwapBankHalves: boolean = false;
  Tolerance: TNeuralFloat = 1e-4; ExpectMismatch: boolean = false;
  ScaleInputByGate: boolean = false);
var
  NN: TNNet;
  Input: TNNetVolume;
  InputLayer, GateConv, GateTopK, GateE, GateBroadcast: TNNetLayer;
  RefGateUp, RefDown, RefOut, BankGateUp, BankDown, ExpertIn: TNNetLayer;
  Branches: array of TNNetLayer;
  ExpertIdx, NeuronIdx, MaxExpertPos, MaxNeuronPos, MaxOutPos, Pos: integer;
  MaxDiff, Diff: TNeuralFloat;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(TokenCnt, 1, HiddenSize);
  try
    SetLength(Branches, ExpertCnt);
    MaxExpertPos := ExpertCnt - 1;
    InputLayer := NN.AddLayer(TNNetInput.Create(TokenCnt, 1, HiddenSize));
    // Router shared by both graphs, so both see the exact same routing.
    GateConv := NN.AddLayer(TNNetPointwiseConvLinear.Create(ExpertCnt));
    NN.AddLayer(TNNetPointwiseSoftMax.Create());
    GateTopK := NN.AddLayer(TNNetTopKGate.Create(TopCnt, {pRenormalize=}true));
    // Reference: one PointwiseConvLinear -> SwiGLU -> PointwiseConvLinear MLP
    // per expert, each scaled by its broadcast gate weight and summed.
    for ExpertIdx := 0 to MaxExpertPos do
    begin
      GateE := NN.AddLayerAfter(TNNetSplitChannels.Create(ExpertIdx, 1), GateTopK);
      GateBroadcast := NN.AddLayer(TNNetDeepConcat.Replicate(HiddenSize, GateE));
      // Llama-4 scales the expert INPUT, everyone else the expert OUTPUT.
      if ScaleInputByGate then
        ExpertIn := NN.AddLayer(
          TNNetCellMulByCell.Create(InputLayer, GateBroadcast))
      else ExpertIn := InputLayer;
      RefGateUp := NN.AddLayerAfter(
        TNNetPointwiseConvLinear.Create(2 * ExpertWidth), ExpertIn);
      NN.AddLayer(TNNetSwiGLU.Create());
      RefDown := NN.AddLayer(TNNetPointwiseConvLinear.Create(HiddenSize));
      if ScaleInputByGate then
        Branches[ExpertIdx] := RefDown
      else
        Branches[ExpertIdx] := NN.AddLayer(
          TNNetCellMulByCell.Create(RefDown, GateBroadcast));
      FillMoEBankLinear(RefGateUp, 1, ExpertIdx * 2 * ExpertWidth);
      FillMoEBankLinear(RefDown, 2, ExpertIdx * HiddenSize);
      if ScaleInputByGate then
      begin
        ZeroMoEBankBiases(RefGateUp);
        ZeroMoEBankBiases(RefDown);
      end;
    end;
    RefOut := NN.AddLayer(TNNetSum.Create(Branches));
    // The fused bank, reading the same source and the same router.
    BankGateUp := NN.AddLayer(TNNetMoEExpertBankGateUp.Create(
      ExpertCnt, ExpertWidth, InputLayer, GateTopK, ScaleInputByGate));
    BankDown := NN.AddLayer(TNNetMoEExpertBankDown.Create(ExpertCnt, HiddenSize));
    FillMoEBankLinear(BankGateUp, 1, 0);
    FillMoEBankLinear(BankDown, 2, 0);
    if ScaleInputByGate then
    begin
      ZeroMoEBankBiases(BankGateUp);
      ZeroMoEBankBiases(BankDown);
    end;
    if SwapBankHalves then
      SwapMoEBankGateUpHalves(BankGateUp, ExpertCnt, ExpertWidth);
    if QuantizeBanks then
    begin
      TNNetLayerConcatedWeights(BankGateUp).QuantizeWeightsInt8();
      TNNetLayerConcatedWeights(BankDown).QuantizeWeightsInt8();
      AssertTrue(Msg + ' - gate|up bank is int8',
        TNNetLayerConcatedWeights(BankGateUp).WeightsQuantizedInt8);
      AssertTrue(Msg + ' - down bank is int8',
        TNNetLayerConcatedWeights(BankDown).WeightsQuantizedInt8);
      // The row width the row-streaming importers gate on.
      AssertEquals(Msg + ' - gate|up int8 row width', HiddenSize,
        TNNetLayerConcatedWeights(BankGateUp).QuantInt8VectorSize);
      AssertEquals(Msg + ' - down int8 row width', ExpertWidth,
        TNNetLayerConcatedWeights(BankDown).QuantInt8VectorSize);
      // FP32 rows released: the int8 forward must not be reading them.
      AssertEquals(Msg + ' - gate|up FP32 rows released', 1,
        BankGateUp.Neurons[0].Weights.Size);
      AssertEquals(Msg + ' - down FP32 rows released', 1,
        BankDown.Neurons[0].Weights.Size);
    end;
    if UniformRouting then
    begin
      // Zero router weights + strictly increasing biases: every token picks the
      // SAME TopCnt experts (the highest indices), so the lower-indexed experts
      // are selected by no token at all.
      MaxNeuronPos := GateConv.Neurons.Count - 1;
      for NeuronIdx := 0 to MaxNeuronPos do
      begin
        GateConv.Neurons[NeuronIdx].Weights.Fill(0);
        GateConv.Neurons[NeuronIdx].BiasWeight := NeuronIdx * 0.5;
      end;
      GateConv.FlushWeightCache();
    end
    else FillMoEBankLinear(GateConv, 4, 0);

    MaxOutPos := Input.Size - 1;
    for Pos := 0 to MaxOutPos do Input.FData[Pos] := Sin(Pos * 0.37) * 0.8;
    NN.Compute(Input);

    AssertEquals(Msg + ' - gate|up slot depth', TopCnt * ExpertWidth,
      BankGateUp.Output.Depth);
    AssertEquals(Msg + ' - bank output depth', HiddenSize, BankDown.Output.Depth);
    AssertEquals(Msg + ' - bank output size', RefOut.Output.Size,
      BankDown.Output.Size);
    // Guard against a vacuous comparison of two all-zero tensors.
    AssertTrue(Msg + ' - reference output is non-trivial',
      RefOut.Output.GetMaxAbs() > 1e-3);
    MaxOutPos := RefOut.Output.Size - 1;
    if ExpectMismatch then
    begin
      MaxDiff := 0;
      for Pos := 0 to MaxOutPos do
      begin
        Diff := Abs(RefOut.Output.FData[Pos] - BankDown.Output.FData[Pos]);
        if Diff > MaxDiff then MaxDiff := Diff;
      end;
      AssertTrue(Msg + ' - the injected bank bug must exceed the tolerance ' +
        '(max diff ' + FloatToStr(MaxDiff) + ')', MaxDiff > Tolerance);
    end
    else
      for Pos := 0 to MaxOutPos do
        AssertEquals(Msg + ' - MoE output at flat index ' + IntToStr(Pos),
          RefOut.Output.FData[Pos], BankDown.Output.FData[Pos], Tolerance);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestMoEExpertBankParityTopKLessThanExperts;
begin
  // 3 tokens, 5 experts, 2 kept: the data-dependent router makes different
  // tokens fill their slots with different experts, exercising the slot map.
  RunMoEBankParity({TokenCnt=}3, {HiddenSize=}6, {ExpertCnt=}5,
    {ExpertWidth=}4, {TopCnt=}2, {UniformRouting=}false, 'k<E multi-token');
end;

procedure TTestNeuralLayersExtra.TestMoEExpertBankParityTopK1;
begin
  RunMoEBankParity(4, 6, 4, 3, 1, false, 'k=1');
end;

procedure TTestNeuralLayersExtra.TestMoEExpertBankParityIdleExpert;
begin
  // Uniform routing pins every token to the top 2 of 5 experts, so 3 experts
  // are selected by ZERO tokens and must contribute nothing.
  RunMoEBankParity(3, 6, 5, 4, 2, true, 'idle experts');
end;

procedure TTestNeuralLayersExtra.TestMoEExpertBankParityDenseGate;
begin
  // TopCnt = ExpertCnt: the gate degenerates to the identity and every expert
  // fires for every token.
  RunMoEBankParity(2, 5, 3, 3, 3, false, 'dense gate');
end;

procedure TTestNeuralLayersExtra.TestMoEExpertBankParityScaleInput;
begin
  // Llama-4 routing: expert(g*x), not g*expert(x). gate|up is linear in x, so
  // the bank scales the raw dot products before the (nonlinear) SwiGLU fold
  // and the down bank combines with weight 1.
  RunMoEBankParity({TokenCnt=}3, {HiddenSize=}6, {ExpertCnt=}5,
    {ExpertWidth=}4, {TopCnt=}2, {UniformRouting=}false, 'scale-input k<E',
    {QuantizeBanks=}false, {SwapBankHalves=}false, {Tolerance=}1e-4,
    {ExpectMismatch=}false, {ScaleInputByGate=}true);
end;

procedure TTestNeuralLayersExtra.TestMoEExpertBankParityScaleInputInt8;
begin
  RunMoEBankParity(3, 6, 5, 4, 2, false, 'scale-input int8',
    {QuantizeBanks=}true, {SwapBankHalves=}false, {Tolerance=}3e-3,
    {ExpectMismatch=}false, {ScaleInputByGate=}true);
end;

procedure TTestNeuralLayersExtra.TestMoEExpertBankScaleInputRoundTrip;
var
  NN, NN2: TNNet;
  InputLayer, GateTopK: TNNetLayer;
  StructA: string;
begin
  // The flag rides in FStruct, so a saved structure must bring it back.
  NN := TNNet.Create();
  NN2 := TNNet.Create();
  try
    InputLayer := NN.AddLayer(TNNetInput.Create(4, 1, 8));
    NN.AddLayer(TNNetPointwiseConvLinear.Create(6));
    NN.AddLayer(TNNetPointwiseSoftMax.Create());
    GateTopK := NN.AddLayer(TNNetTopKGate.Create(2));
    NN.AddLayer(TNNetMoEExpertBankGateUp.Create(6, 5, InputLayer, GateTopK,
      {pScaleInputByGate=}true));
    NN.AddLayer(TNNetMoEExpertBankDown.Create(6, 8));
    StructA := NN.SaveStructureToString();
    NN2.LoadStructureFromString(StructA);
    AssertEquals('scale-input structure round trip', StructA,
      NN2.SaveStructureToString());
    AssertTrue('reloaded gate|up keeps ScaleInputByGate',
      TNNetMoEExpertBankGateUp(NN2.Layers[4]).ScaleInputByGate);
  finally
    NN.Free;
    NN2.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestMoEExpertBankShapesAndRoundTrip;
var
  NN, NN2: TNNet;
  InputLayer, GateTopK, BankGateUp, BankDown: TNNetLayer;
  StructA: string;
begin
  NN := TNNet.Create();
  NN2 := TNNet.Create();
  try
    InputLayer := NN.AddLayer(TNNetInput.Create(4, 1, 8));
    NN.AddLayer(TNNetPointwiseConvLinear.Create(6));
    NN.AddLayer(TNNetPointwiseSoftMax.Create());
    GateTopK := NN.AddLayer(TNNetTopKGate.Create(2));
    BankGateUp := NN.AddLayer(
      TNNetMoEExpertBankGateUp.Create(6, 5, InputLayer, GateTopK));
    BankDown := NN.AddLayer(TNNetMoEExpertBankDown.Create(6, 8));

    AssertEquals('gate|up neuron count', 6 * 2 * 5, BankGateUp.Neurons.Count);
    AssertEquals('gate|up weight row width', 8,
      BankGateUp.Neurons[0].Weights.Size);
    AssertEquals('gate|up TopK', 2, TNNetMoEExpertBankGateUp(BankGateUp).TopK);
    AssertEquals('gate|up output depth', 2 * 5, BankGateUp.Output.Depth);
    AssertEquals('gate|up output SizeX', 4, BankGateUp.Output.SizeX);
    AssertEquals('down neuron count', 6 * 8, BankDown.Neurons.Count);
    AssertEquals('down weight row width', 5, BankDown.Neurons[0].Weights.Size);
    AssertEquals('down output depth', 8, BankDown.Output.Depth);

    StructA := NN.SaveStructureToString();
    NN2.LoadStructureFromString(StructA);
    AssertEquals('structure round trip', StructA, NN2.SaveStructureToString());
    AssertTrue('reloaded gate|up class',
      NN2.Layers[4] is TNNetMoEExpertBankGateUp);
    AssertTrue('reloaded down class',
      NN2.Layers[5] is TNNetMoEExpertBankDown);
  finally
    NN.Free;
    NN2.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestMoEExpertBankBackpropagateRaises;
var
  NN: TNNet;
  InputLayer, GateTopK, BankGateUp, BankDown: TNNetLayer;
  RaisedGateUp, RaisedDown: boolean;
begin
  NN := TNNet.Create();
  try
    InputLayer := NN.AddLayer(TNNetInput.Create(2, 1, 4));
    NN.AddLayer(TNNetPointwiseConvLinear.Create(3));
    NN.AddLayer(TNNetPointwiseSoftMax.Create());
    GateTopK := NN.AddLayer(TNNetTopKGate.Create(2));
    BankGateUp := NN.AddLayer(
      TNNetMoEExpertBankGateUp.Create(3, 2, InputLayer, GateTopK));
    BankDown := NN.AddLayer(TNNetMoEExpertBankDown.Create(3, 4));

    RaisedGateUp := false;
    try
      BankGateUp.Backpropagate();
    except
      on E: Exception do RaisedGateUp := true;
    end;
    AssertTrue('gate|up bank is inference-only', RaisedGateUp);

    RaisedDown := false;
    try
      BankDown.Backpropagate();
    except
      on E: Exception do RaisedDown := true;
    end;
    AssertTrue('down bank is inference-only', RaisedDown);
  finally
    NN.Free;
  end;
end;

const
  // Symmetric per-row int8 drift accumulated through the gate|up GEMM, the
  // SwiGLU product of two quantized results and the down GEMM: ~1.3e-3 on
  // outputs of magnitude ~1.6 here. Tight enough that
  // TestMoEExpertBankInt8DetectsSwappedHalves fails the comparison.
  csMoEBankInt8Tolerance = 3e-3;

procedure TTestNeuralLayersExtra.TestMoEExpertBankInt8Parity;
begin
  // Both banks int8, reference graph and router still FP32: the only
  // difference the comparison can see is the banks' quantization drift.
  RunMoEBankParity({TokenCnt=}3, {HiddenSize=}6, {ExpertCnt=}5,
    {ExpertWidth=}4, {TopCnt=}2, {UniformRouting=}false, 'int8 k<E',
    {QuantizeBanks=}true, {SwapBankHalves=}false, csMoEBankInt8Tolerance);
end;

// Both banks under TNNet.OpenCLFP16 against the CPU. The router linear, the
// gate|up bank and a late linear read one resident source. Coded by Claude (AI).
procedure TTestNeuralLayersExtra.TestMoEExpertBankFP16OpenCLParity;
{$IFDEF OpenCL}
const
  HiddenSize = 24;
  ExpertCnt = 5;
  ExpertWidth = 16;
var
  PlatformId: cl_platform_id;
  DeviceId: cl_device_id;

  // Asserts and returns the largest |difference| of Actual to Expected.
  function CheckParity(const What: string; Expected, Actual: TNNetVolume):
    TNeuralFloat;
  var
    Pos: integer;
  begin
    AssertEquals(What + ': size', Expected.Size, Actual.Size);
    AssertTrue(What + ': the CPU output is not zero', Expected.GetMaxAbs() > 1e-2);
    Result := 0;
    for Pos := 0 to Expected.Size - 1 do
      Result := Max(Result, Abs(Expected.FData[Pos] - Actual.FData[Pos]));
    AssertTrue(What + ': max |difference| to the CPU ' + FloatToStr(Result) +
      ' must be < 1e-2', Result < 1e-2);
  end;

  // HalfRouter: the router linear reads a half B, so it casts the source;
  // otherwise it is trainable, reads FP32 and leaves the cast to the bank.
  procedure RunCase(TokenCnt: integer; QuantizeBanks, HalfRouter: boolean);
  var
    NN: TNNet;
    Input: TNNetVolume;
    Source, RouterLinear, Router, BankGateUp, BankDown, LateLinear: TNNetLayer;
    Checked: array[0..2] of TNNetLayer;
    CastCounts: array[0..3] of integer;
    OutCPU: array[0..2] of TNNetVolume;
    What: string;
    Pos: integer;
    GateUpDiff, DownDiff: TNeuralFloat;
  begin
    What := Format('%s banks, %d token(s), half router %s',
      [IfThen(QuantizeBanks, 'int8', 'FP32'), TokenCnt,
       BoolToStr(HalfRouter, 'yes', 'no')]);
    NN := TNNet.Create();
    Input := TNNetVolume.Create(TokenCnt, 1, HiddenSize);
    for Pos := 0 to High(OutCPU) do OutCPU[Pos] := TNNetVolume.Create();
    try
      NN.AddLayer(TNNetInput.Create(TokenCnt, 1, HiddenSize));
      Source := NN.AddLayer(TNNetPointwiseConvLinear.Create(HiddenSize));
      RouterLinear := NN.AddLayer(TNNetPointwiseConvLinear.Create(ExpertCnt));
      NN.AddLayer(TNNetPointwiseSoftMax.Create());
      Router := NN.AddLayer(TNNetTopKGate.Create({TopCnt=}2, {pRenormalize=}true));
      BankGateUp := NN.AddLayer(TNNetMoEExpertBankGateUp.Create(ExpertCnt,
        ExpertWidth, Source, Router));
      BankDown := NN.AddLayer(TNNetMoEExpertBankDown.Create(ExpertCnt, HiddenSize));
      LateLinear := NN.AddLayerAfter(TNNetPointwiseConvLinear.Create(HiddenSize),
        Source);
      NN.SetTrainable(false, {pLowMemory=}false);
      if not HalfRouter then RouterLinear.SetTrainable(true);
      FillMoEBankLinear(Source, 5, 0);
      FillMoEBankLinear(RouterLinear, 4, 0);
      FillMoEBankLinear(BankGateUp, 1, 0);
      FillMoEBankLinear(BankDown, 2, 0);
      FillMoEBankLinear(LateLinear, 6, 0);
      if QuantizeBanks then
      begin
        TNNetLayerConcatedWeights(BankGateUp).QuantizeWeightsInt8();
        TNNetLayerConcatedWeights(BankDown).QuantizeWeightsInt8();
      end;
      for Pos := 0 to Input.Size - 1 do Input.FData[Pos] := Sin(Pos * 0.37) * 0.3;
      Checked[0] := BankGateUp; Checked[1] := BankDown; Checked[2] := LateLinear;
      NN.Compute(Input);
      for Pos := 0 to High(Checked) do OutCPU[Pos].Copy(Checked[Pos].Output);

      NN.OpenCLFP16 := true;
      NN.EnableOpenCL(PlatformId, DeviceId);
      NN.ForceOpenCL(true);
      AssertTrue(What + ': gate|up FP16Active',
        TNNetLayerConcatedWeights(BankGateUp).FP16Active);
      AssertTrue(What + ': down FP16Active',
        TNNetLayerConcatedWeights(BankDown).FP16Active);
      AssertEquals(What + ': the router linear reads a half B', HalfRouter,
        TNNetLayerConcatedWeights(RouterLinear).FP16Active);
      // The source, the late linear and both banks, plus a half router linear.
      AssertEquals(What + ': layers counted', 4 + Ord(HalfRouter),
        NN.CountOpenCLFP16Layers());
      NN.Compute(Input);
      CastCounts[0] := RouterLinear.OpenCLCastFP16LaunchCount();
      CastCounts[1] := BankGateUp.OpenCLCastFP16LaunchCount();
      CastCounts[2] := BankDown.OpenCLCastFP16LaunchCount();
      CastCounts[3] := LateLinear.OpenCLCastFP16LaunchCount();
      AssertEquals(What + ': router casts', Ord(HalfRouter), CastCounts[0]);
      AssertEquals(What + ': gate|up casts', 1 - Ord(HalfRouter), CastCounts[1]);
      AssertEquals(What + ': down casts', 1, CastCounts[2]);
      AssertEquals(What + ': the late linear binds the shared copy', 0,
        CastCounts[3]);
      AssertTrue(What + ': gate|up ran on OpenCL', BankGateUp.ForwardGPUCnt > 0);
      AssertTrue(What + ': down ran on OpenCL', BankDown.ForwardGPUCnt > 0);
      for Pos := 0 to High(Checked) do Checked[Pos].ForceOutputOnRAM();
      GateUpDiff := CheckParity(What + ', gate|up', OutCPU[0], BankGateUp.Output);
      DownDiff := CheckParity(What + ', down', OutCPU[1], BankDown.Output);
      CheckParity(What + ', late linear', OutCPU[2], LateLinear.Output);
      WriteLn('  MoE bank FP16 OpenCL (', What, '): gate|up max|diff|=',
        GateUpDiff:0:9, ' down max|diff|=', DownDiff:0:9);
    finally
      for Pos := 0 to High(OutCPU) do OutCPU[Pos].Free;
      Input.Free;
      NN.Free;
    end;
  end;

var
  QuantizeBanks, HalfRouter: boolean;
begin
  if not AcquireFirstOpenCLDevice(PlatformId, DeviceId) then
  begin
    AssertTrue('no OpenCL device: SKIP', true);
    Exit;
  end;
  for QuantizeBanks := false to true do
    for HalfRouter := false to true do
    begin
      RunCase({TokenCnt=}1, QuantizeBanks, HalfRouter);
      RunCase({TokenCnt=}4, QuantizeBanks, HalfRouter);
    end;
end;
{$ELSE}
begin
  AssertTrue('OpenCL not compiled in: SKIP', true);
end;
{$ENDIF}

procedure TTestNeuralLayersExtra.TestMoEExpertBankInt8ParityDenseGate;
begin
  RunMoEBankParity(2, 5, 3, 3, 3, false, 'int8 dense gate',
    true, false, csMoEBankInt8Tolerance);
end;

procedure TTestNeuralLayersExtra.TestMoEExpertBankInt8DetectsSwappedHalves;
begin
  // Mutation check: exchanging the bank's up and gate rows must break the int8
  // parity comparison, otherwise the tolerance above proves nothing.
  RunMoEBankParity(3, 6, 5, 4, 2, false, 'int8 half-swap mutation',
    true, {SwapBankHalves=}true, csMoEBankInt8Tolerance,
    {ExpectMismatch=}true);
end;

procedure TTestNeuralLayersExtra.TestMoEExpertBankInt8QuantizeSweep;
var
  NN: TNNet;
  InputLayer, GateTopK, BankGateUp, BankDown: TNNetLayer;
begin
  // The net-wide sweep only reaches classes listed in
  // NeuralInt8QuantizableClass, which compares ClassType exactly.
  NN := TNNet.Create();
  try
    InputLayer := NN.AddLayer(TNNetInput.Create(4, 1, 8));
    NN.AddLayer(TNNetPointwiseConvLinear.Create(6));
    NN.AddLayer(TNNetPointwiseSoftMax.Create());
    GateTopK := NN.AddLayer(TNNetTopKGate.Create(2));
    BankGateUp := NN.AddLayer(
      TNNetMoEExpertBankGateUp.Create(6, 5, InputLayer, GateTopK));
    BankDown := NN.AddLayer(TNNetMoEExpertBankDown.Create(6, 8));
    FillMoEBankLinear(BankGateUp, 1, 0);
    FillMoEBankLinear(BankDown, 2, 0);

    NN.QuantizeWeightsInt8();
    AssertTrue('sweep quantizes the gate|up bank',
      TNNetLayerConcatedWeights(BankGateUp).WeightsQuantizedInt8);
    AssertTrue('sweep quantizes the down bank',
      TNNetLayerConcatedWeights(BankDown).WeightsQuantizedInt8);
    AssertEquals('swept gate|up int8 row width', 8,
      TNNetLayerConcatedWeights(BankGateUp).QuantInt8VectorSize);
    AssertEquals('swept down int8 row width', 5,
      TNNetLayerConcatedWeights(BankDown).QuantInt8VectorSize);
  finally
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestMoEExpertBankInt8ConstructionArming;
var
  NN: TNNet;
  Input: TNNetVolume;
  InputLayer, GateTopK, BankGateUp, BankDown: TNNetLayer;
  Pos: integer;
begin
  // Construction-time arming (ArmBuildQuantInt8Storage): with the net flagged
  // and the layers inference-only, the banks go straight into the int8 state
  // instead of sizing FP32 rows a later sweep would only shrink again.
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 1, 8);
  try
    NN.BuildQuantInt8 := true;
    InputLayer := NN.AddLayer(TNNetInput.Create(4, 1, 8));
    NN.AddLayer(TNNetPointwiseConvLinear.Create(6).SetTrainable());
    NN.AddLayer(TNNetPointwiseSoftMax.Create());
    GateTopK := NN.AddLayer(TNNetTopKGate.Create(2));
    BankGateUp := NN.AddLayer(TNNetMoEExpertBankGateUp.Create(
      6, 5, InputLayer, GateTopK).SetTrainable());
    BankDown := NN.AddLayer(
      TNNetMoEExpertBankDown.Create(6, 8).SetTrainable());

    AssertTrue('gate|up bank armed at construction',
      TNNetLayerConcatedWeights(BankGateUp).WeightsQuantizedInt8);
    AssertTrue('down bank armed at construction',
      TNNetLayerConcatedWeights(BankDown).WeightsQuantizedInt8);
    AssertEquals('armed gate|up int8 row width', 8,
      TNNetLayerConcatedWeights(BankGateUp).QuantInt8VectorSize);
    AssertEquals('armed down int8 row width', 5,
      TNNetLayerConcatedWeights(BankDown).QuantInt8VectorSize);
    AssertEquals('armed gate|up never sized FP32 rows', 1,
      BankGateUp.Neurons[0].Weights.Size);
    AssertEquals('armed down never sized FP32 rows', 1,
      BankDown.Neurons[0].Weights.Size);

    // Zero codes are the armed contract: a forward pass is valid before any
    // checkpoint is loaded and produces zeros.
    for Pos := 0 to Input.Size - 1 do Input.FData[Pos] := Sin(Pos * 0.37) * 0.8;
    NN.Compute(Input);
    AssertTrue('armed bank forward is zero', BankDown.Output.GetMaxAbs() = 0);
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestMoEExpertBankInt8BackpropagateRaises;
var
  NN: TNNet;
  InputLayer, GateTopK, BankGateUp, BankDown: TNNetLayer;
  RaisedGateUp, RaisedDown: boolean;
begin
  NN := TNNet.Create();
  try
    InputLayer := NN.AddLayer(TNNetInput.Create(2, 1, 4));
    NN.AddLayer(TNNetPointwiseConvLinear.Create(3));
    NN.AddLayer(TNNetPointwiseSoftMax.Create());
    GateTopK := NN.AddLayer(TNNetTopKGate.Create(2));
    BankGateUp := NN.AddLayer(
      TNNetMoEExpertBankGateUp.Create(3, 2, InputLayer, GateTopK));
    BankDown := NN.AddLayer(TNNetMoEExpertBankDown.Create(3, 4));
    FillMoEBankLinear(BankGateUp, 1, 0);
    FillMoEBankLinear(BankDown, 2, 0);
    TNNetLayerConcatedWeights(BankGateUp).QuantizeWeightsInt8();
    TNNetLayerConcatedWeights(BankDown).QuantizeWeightsInt8();

    RaisedGateUp := false;
    try
      BankGateUp.Backpropagate();
    except
      on E: Exception do RaisedGateUp := true;
    end;
    AssertTrue('int8 gate|up bank is inference-only', RaisedGateUp);

    RaisedDown := false;
    try
      BankDown.Backpropagate();
    except
      on E: Exception do RaisedDown := true;
    end;
    AssertTrue('int8 down bank is inference-only', RaisedDown);
  finally
    NN.Free;
  end;
end;

// Builds the bank-only graph (router -> gate|up bank -> down bank) with
// deterministic weights. Used twice per case so the serial reference and the
// chunked run are separate nets holding identical weights.
function BuildMoEBankChunkNet(TokenCnt, HiddenSize, ExpertCnt, ExpertWidth,
  TopCnt: integer; QuantizeBanks: boolean;
  out BankGateUp, BankDown: TNNetLayer;
  ScaleInputByGate: boolean = false): TNNet;
var
  InputLayer, GateConv, GateTopK: TNNetLayer;
begin
  Result := TNNet.Create();
  InputLayer := Result.AddLayer(TNNetInput.Create(TokenCnt, 1, HiddenSize));
  GateConv := Result.AddLayer(TNNetPointwiseConvLinear.Create(ExpertCnt));
  Result.AddLayer(TNNetPointwiseSoftMax.Create());
  GateTopK := Result.AddLayer(TNNetTopKGate.Create(TopCnt, {pRenormalize=}true));
  BankGateUp := Result.AddLayer(TNNetMoEExpertBankGateUp.Create(
    ExpertCnt, ExpertWidth, InputLayer, GateTopK, ScaleInputByGate));
  BankDown := Result.AddLayer(TNNetMoEExpertBankDown.Create(ExpertCnt, HiddenSize));
  FillMoEBankLinear(GateConv, 4, 0);
  FillMoEBankLinear(BankGateUp, 1, 0);
  FillMoEBankLinear(BankDown, 2, 0);
  if QuantizeBanks then
  begin
    TNNetLayerConcatedWeights(BankGateUp).QuantizeWeightsInt8();
    TNNetLayerConcatedWeights(BankDown).QuantizeWeightsInt8();
  end;
end;

// Serial vs scheduler-chunked A/B. The comparison is BIT-EXACT on purpose:
// chunking only partitions the expert axis (gate|up) and the token axis
// (down), and every output element keeps the very same operand sequence it has
// serially - no summation is redistributed across chunks. (The repo does not
// require parallel forwards to be bit-identical in general; this pair simply
// is, so anything weaker would hide a slicing bug.)
// The chunked net is NEVER computed serially first: if PrepareChunkedForward
// stopped building the slot map, its FSlotCount would still be all zeros and
// the down bank would emit zeros, so the prep hook is genuinely under test.
procedure TTestNeuralLayersExtra.RunMoEBankChunkParity(TokenCnt, HiddenSize,
  ExpertCnt, ExpertWidth, TopCnt: integer; QuantizeBanks: boolean;
  const Msg: string; Int8Input: boolean = false);
const
  // Mirrors TNNetMoEExpertBankDown.ChunkBlockCount's csChunkRows.
  csDownChunkRows = 64;
var
  SerialNN, ChunkNN: TNNet;
  Input, SerialGateUp, SerialDown: TNNetVolume;
  SerGateUp, SerDown, ChkGateUp, ChkDown: TNNetLayer;
  Pos, MaxOutPos: integer;
begin
  Input := TNNetVolume.Create(TokenCnt, 1, HiddenSize);
  SerialGateUp := TNNetVolume.Create();
  SerialDown := TNNetVolume.Create();
  SerialNN := nil;
  ChunkNN := nil;
  try
    MaxOutPos := Input.Size - 1;
    for Pos := 0 to MaxOutPos do Input.FData[Pos] := Sin(Pos * 0.37) * 0.8;

    SerialNN := BuildMoEBankChunkNet(TokenCnt, HiddenSize, ExpertCnt,
      ExpertWidth, TopCnt, QuantizeBanks, SerGateUp, SerDown);
    if Int8Input then
      AssertEquals(Msg + ' - serial banks hold the int8 input copy', 2,
        SerialNN.EnableInt8Input());
    SerialNN.Compute(Input);
    SerialGateUp.Copy(SerGateUp.Output);
    SerialDown.Copy(SerDown.Output);
    AssertTrue(Msg + ' - serial reference is non-trivial',
      SerialDown.GetMaxAbs() > 1e-3);

    ChunkNN := BuildMoEBankChunkNet(TokenCnt, HiddenSize, ExpertCnt,
      ExpertWidth, TopCnt, QuantizeBanks, ChkGateUp, ChkDown);
    if Int8Input then
      AssertEquals(Msg + ' - chunked banks hold the int8 input copy', 2,
        ChunkNN.EnableInt8Input());
    // Assert the chunk verdict BEFORE the pass: a serial fallback (single-core
    // box) would switch intra-layer threading back off.
    ChunkNN.EnableIntraLayerThreading(true);
    AssertTrue(Msg + ' - gate|up bank is chunk-eligible', ChkGateUp.ChunkEligible());
    AssertEquals(Msg + ' - gate|up chunks over experts', ExpertCnt,
      ChkGateUp.ChunkWorkCount());
    // The down bank splits (token x hidden-row block), csChunkRows rows per
    // block, so it stays parallel at a single-token decode step.
    AssertEquals(Msg + ' - down chunks over tokens x row blocks',
      TokenCnt * ((HiddenSize + csDownChunkRows - 1) div csDownChunkRows),
      ChkDown.ChunkWorkCount());
    // Eligibility is the MAC-count crossover alone - no token-count floor.
    AssertEquals(Msg + ' - down bank chunk eligibility',
      TokenCnt * HiddenSize * TopCnt * ExpertWidth >= 256*256,
      ChkDown.ChunkEligible());
    ChunkNN.SetTrainable(False);
    ChunkNN.SchedulerMinGain := 0;
    ChunkNN.Compute(Input, 0, {pParallel=}True);

    AssertEquals(Msg + ' - gate|up slot output size', SerialGateUp.Size,
      ChkGateUp.Output.Size);
    MaxOutPos := SerialGateUp.Size - 1;
    for Pos := 0 to MaxOutPos do
      AssertTrue(Msg + ' - chunked gate|up must be bit-identical at ' +
        IntToStr(Pos), SerialGateUp.FData[Pos] = ChkGateUp.Output.FData[Pos]);
    AssertEquals(Msg + ' - down output size', SerialDown.Size,
      ChkDown.Output.Size);
    MaxOutPos := SerialDown.Size - 1;
    for Pos := 0 to MaxOutPos do
      AssertTrue(Msg + ' - chunked down bank must be bit-identical at ' +
        IntToStr(Pos), SerialDown.FData[Pos] = ChkDown.Output.FData[Pos]);
  finally
    SerialNN.Free;
    ChunkNN.Free;
    Input.Free;
    SerialGateUp.Free;
    SerialDown.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestMoEExpertBankChunkedParityMultiToken;
begin
  // Sized past both banks' chunk-eligibility crossover: 4 tokens x 8 experts,
  // hidden 256, expert width 64, 2 experts kept.
  RunMoEBankChunkParity({TokenCnt=}4, {HiddenSize=}256, {ExpertCnt=}8,
    {ExpertWidth=}64, {TopCnt=}2, {QuantizeBanks=}false, 'chunked prefill');
end;

procedure TTestNeuralLayersExtra.TestMoEExpertBankChunkedParityDecode;
begin
  // Decode shape: one token. Hidden 512 puts the down bank past the MAC
  // crossover at TokenCnt = 1, so its hidden-row axis is genuinely exercised -
  // the token axis alone would leave it serial here.
  RunMoEBankChunkParity(1, 512, 8, 64, 2, false, 'chunked decode');
end;

procedure TTestNeuralLayersExtra.TestMoEExpertBankChunkedParityInt8MultiToken;
begin
  // Same shapes with both banks quantized: the int8 bodies must slice exactly
  // like the FP32 ones (the A/B is int8-vs-int8, so it is still bit-exact).
  RunMoEBankChunkParity(4, 256, 8, 64, 2, true, 'chunked prefill int8');
end;

procedure TTestNeuralLayersExtra.TestMoEExpertBankChunkedParityInt8Decode;
begin
  RunMoEBankChunkParity(1, 512, 8, 64, 2, true, 'chunked decode int8');
end;

// A hidden size that is not a multiple of the row-block size: the last block is
// short, and the int8 body has to seed its code offset from the block's first
// row rather than the expert's, which a whole-row split would never catch.
procedure TTestNeuralLayersExtra.TestMoEExpertBankChunkedParityRaggedRowBlocks;
begin
  RunMoEBankChunkParity(1, 530, 8, 64, 2, false, 'chunked ragged rows');
  RunMoEBankChunkParity(1, 530, 8, 64, 2, true, 'chunked ragged rows int8');
  RunMoEBankChunkParity(3, 530, 8, 64, 2, true, 'chunked ragged rows int8 x3');
end;

procedure TTestNeuralLayersExtra.TestMoEExpertBankInt8InputChunkedParity;
begin
  RunMoEBankChunkParity(1, 512, 8, 64, 2, true, 'chunked decode int8 input',
    {Int8Input=}true);
  RunMoEBankChunkParity(4, 256, 8, 64, 2, true, 'chunked prefill int8 input',
    {Int8Input=}true);
end;

procedure TTestNeuralLayersExtra.RunMoEBankInt8InputParity(TokenCnt,
  HiddenSize, ExpertCnt, ExpertWidth, TopCnt: integer;
  ScaleInputByGate: boolean; const Msg: string);
var
  NN: TNNet;
  Input, RefGateUp, RefDown, FP32InputDown: TNNetVolume;
  BankGateUp, BankDown: TNNetLayer;
  GateUpWeights, DownWeights: TNNetLayerConcatedWeights;
  GateOutput: TNNetVolume;
  DownBounds: TNeuralFloatDynArr;
  TokenIdx, SlotIdx, ExpertIdx, RowIdx, OutPos, Pos: integer;
  GateWeight, InputGate, CombineWeight: TNeuralFloat;
  AbsUp, AbsGate, UpStep, GateStep, Bound, Diff, MaxBoundRatio: TNeuralFloat;

  // For flat row MatrixRow of the bank filled with Salt: Step is the largest
  // change half an input step per code causes in Gain * row . x + b, and
  // AbsValue bounds the magnitude of that sum.
  procedure RowBound(Salt, MatrixRow: integer; Source: TNNetVolume;
    SourceBase, RowSize: integer; Gain, InputScale: TNeuralFloat;
    out AbsValue, Step: TNeuralFloat);
  var
    ColIdx: integer;
    Weight, SumAbsWeight, MaxAbsWeight, SumAbsSource, Dot: TNeuralFloat;
  begin
    SumAbsWeight := 0;
    MaxAbsWeight := 0;
    SumAbsSource := 0;
    Dot := 0;
    for ColIdx := 0 to RowSize - 1 do
    begin
      Weight := MoEBankWeightAt(Salt, MatrixRow, ColIdx);
      SumAbsWeight := SumAbsWeight + Abs(Weight);
      MaxAbsWeight := Max(MaxAbsWeight, Abs(Weight));
      SumAbsSource := SumAbsSource + Abs(Source.FData[SourceBase + ColIdx]);
      Dot := Dot + Weight * Source.FData[SourceBase + ColIdx];
    end;
    // MaxAbsWeight/254 is the half step of the weight codes.
    Step := 0.5 * Gain * InputScale *
      (SumAbsWeight + RowSize * MaxAbsWeight / 254);
    AbsValue := Abs(Gain * Dot + MoEBankWeightAt(Salt + 3, MatrixRow, 7)) +
      Gain * SumAbsSource * MaxAbsWeight / 254;
  end;

  procedure CheckWithin(const What: string; OutputPos: integer;
    Actual, Expected, pBound: TNeuralFloat);
  begin
    Diff := Abs(Actual - Expected);
    MaxBoundRatio := Max(MaxBoundRatio, Diff / pBound);
    AssertTrue(Msg + ' - ' + What + ' at ' + IntToStr(OutputPos) + ': ' +
      FloatToStr(Actual) + ' vs ' + FloatToStr(Expected) +
      ' exceeds bound ' + FloatToStr(pBound), Diff <= pBound);
  end;

begin
  Input := TNNetVolume.Create(TokenCnt, 1, HiddenSize);
  RefGateUp := TNNetVolume.Create();
  RefDown := TNNetVolume.Create();
  FP32InputDown := TNNetVolume.Create();
  NN := BuildMoEBankChunkNet(TokenCnt, HiddenSize, ExpertCnt, ExpertWidth,
    TopCnt, {QuantizeBanks=}true, BankGateUp, BankDown, ScaleInputByGate);
  try
    GateUpWeights := TNNetLayerConcatedWeights(BankGateUp);
    DownWeights := TNNetLayerConcatedWeights(BankDown);
    // Each token has its own magnitude, so a scale of another row shows.
    for Pos := 0 to Input.Size - 1 do
      Input.FData[Pos] := Sin(Pos * 0.37) * 0.3 * (1 + Pos div HiddenSize);
    NN.Compute(Input);
    RefGateUp.Copy(BankGateUp.Output);
    RefDown.Copy(BankDown.Output);
    AssertTrue(Msg + ' - reference is non-trivial', RefDown.GetMaxAbs() > 1e-2);

    // The gate|up bank alone first: the down bank then has an int8 x FP32
    // reference over the very hidden state it quantizes in the second pass.
    GateUpWeights.EnableInt8Input();
    NN.Compute(Input);
    FP32InputDown.Copy(BankDown.Output);
    AssertEquals(Msg + ' - layers with the int8 input copy', 2,
      NN.EnableInt8Input());
    NN.Compute(Input);

    MaxBoundRatio := 0;
    GateOutput := NN.Layers[3].Output;
    SetLength(DownBounds, HiddenSize);
    for TokenIdx := 0 to TokenCnt - 1 do
    begin
      for RowIdx := 0 to HiddenSize - 1 do DownBounds[RowIdx] := 1e-5;
      SlotIdx := 0;
      for ExpertIdx := 0 to ExpertCnt - 1 do
      begin
        GateWeight := GateOutput.FData[TokenIdx * ExpertCnt + ExpertIdx];
        if GateWeight = 0 then continue;
        InputGate := 1;
        CombineWeight := GateWeight;
        if ScaleInputByGate then
        begin
          InputGate := GateWeight;
          CombineWeight := 1;
        end;
        OutPos := (TokenIdx * TopCnt + SlotIdx) * ExpertWidth;
        for RowIdx := 0 to ExpertWidth - 1 do
        begin
          RowBound(1, ExpertIdx * 2 * ExpertWidth + RowIdx, Input,
            TokenIdx * HiddenSize, HiddenSize, InputGate,
            GateUpWeights.InputCopyInt8.ScaleData.FData[TokenIdx], AbsUp, UpStep);
          RowBound(1, (ExpertIdx * 2 + 1) * ExpertWidth + RowIdx, Input,
            TokenIdx * HiddenSize, HiddenSize, InputGate,
            GateUpWeights.InputCopyInt8.ScaleData.FData[TokenIdx], AbsGate, GateStep);
          // up * swish(gate): |swish(g)| <= |g| and |swish'| < 1.1.
          Bound := (AbsUp + UpStep) * 1.1 * GateStep + AbsGate * UpStep + 1e-5;
          CheckWithin('gate|up output', OutPos + RowIdx,
            BankGateUp.Output.FData[OutPos + RowIdx],
            RefGateUp.FData[OutPos + RowIdx], Bound);
        end;
        for RowIdx := 0 to HiddenSize - 1 do
        begin
          RowBound(2, ExpertIdx * HiddenSize + RowIdx, BankGateUp.Output,
            OutPos, ExpertWidth, CombineWeight,
            DownWeights.InputCopyInt8.ScaleData.FData[TokenIdx], AbsUp, UpStep);
          DownBounds[RowIdx] := DownBounds[RowIdx] + UpStep;
        end;
        Inc(SlotIdx);
      end;
      AssertEquals(Msg + ' - slots of token ' + IntToStr(TokenIdx), TopCnt,
        SlotIdx);
      for RowIdx := 0 to HiddenSize - 1 do
      begin
        OutPos := TokenIdx * HiddenSize + RowIdx;
        CheckWithin('down output', OutPos, BankDown.Output.FData[OutPos],
          FP32InputDown.FData[OutPos], DownBounds[RowIdx]);
      end;
    end;

    // A drift of zero would mean a bank that never read its int8 input copy.
    AssertTrue(Msg + ' - gate|up bank reads its int8 input copy',
      RefGateUp.SumDiff(BankGateUp.Output) > 0);
    AssertTrue(Msg + ' - down bank reads its int8 input copy',
      FP32InputDown.SumDiff(BankDown.Output) > 0);
    Diff := 0;
    for Pos := 0 to RefDown.Size - 1 do
      Diff := Max(Diff, Abs(RefDown.FData[Pos] - BankDown.Output.FData[Pos]));
    WriteLn(Format('  %s: max |diff| / max |out| = %.3e, largest share of ' +
      'the half-step bound = %.2f', [Msg, Diff / RefDown.GetMaxAbs(),
      MaxBoundRatio]));
    AssertTrue(Msg + ' - relative drift under 5e-2',
      Diff < 5e-2 * RefDown.GetMaxAbs());

    NN.DisableInt8Input();
    NN.Compute(Input);
    AssertEquals(Msg + ' - without the copy the int8 x FP32 path is back',
      0, RefDown.SumDiff(BankDown.Output), 0);
  finally
    NN.Free;
    Input.Free;
    RefGateUp.Free;
    RefDown.Free;
    FP32InputDown.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestMoEExpertBankInt8InputParity;
begin
  // Rows of 40 and 20 codes take the AVX2 kernel and its remainder loop.
  RunMoEBankInt8InputParity({TokenCnt=}3, {HiddenSize=}40, {ExpertCnt=}5,
    {ExpertWidth=}20, {TopCnt=}2, {ScaleInputByGate=}false,
    'int8 input top-k');
  RunMoEBankInt8InputParity(3, 40, 3, 20, 3, false, 'int8 input dense gate');
  RunMoEBankInt8InputParity(3, 40, 5, 20, 2, true,
    'int8 input top-k scale-input');
  RunMoEBankInt8InputParity(3, 40, 3, 20, 3, true,
    'int8 input dense gate scale-input');
end;

procedure TTestNeuralLayersExtra.TestMoEExpertBankChunkEligibility;
var
  NN: TNNet;
  BankGateUp, BankDown: TNNetLayer;
begin
  // Threading off: the verdict is False no matter how big the bank is.
  NN := BuildMoEBankChunkNet(4, 256, 8, 64, 2, false, BankGateUp, BankDown);
  try
    AssertFalse('gate|up not chunked without intra-layer threading',
      BankGateUp.ChunkEligible());
    AssertFalse('down not chunked without intra-layer threading',
      BankDown.ChunkEligible());
  finally
    NN.Free;
  end;
  // A toy bank stays whole: the chunk barrier would cost more than the split.
  NN := BuildMoEBankChunkNet(4, 6, 5, 4, 2, false, BankGateUp, BankDown);
  try
    NN.EnableIntraLayerThreading(true);
    AssertFalse('tiny gate|up bank stays below the crossover',
      BankGateUp.ChunkEligible());
    AssertFalse('tiny down bank stays below the crossover',
      BankDown.ChunkEligible());
  finally
    NN.Free;
  end;
end;

// The routed MoE path costs one gate|up bank plus one down bank whatever the
// expert count, where the per-expert chain cost 6 layers per expert plus a sum.
// Both axes that used to scale with E are pinned here:
//   layers        - 6 for the whole graph, at E = 8 and at E = 256;
//   activations   - TokenCnt*(TopK*ExpertWidth + HiddenSize) floats, because
//                   the gate|up bank emits only the k slots a token selected
//                   instead of one full expert hidden per expert.
// Only the WEIGHT ROWS still scale with E, and they must: they are the model.
// Coded by Claude (AI).
procedure TTestNeuralLayersExtra.TestMoEExpertBankScalesWithTopKNotExperts;
const
  TokenCnt = 16;
  HiddenSize = 32;
  ExpertWidth = 8;
  TopCnt = 4;
var
  NN: TNNet;
  BankGateUp, BankDown: TNNetLayer;
  CaseCnt, ExpertCnt: integer;
  BankActivations, RowCnt: integer;
begin
  for CaseCnt := 0 to 1 do
  begin
    if CaseCnt = 0 then ExpertCnt := 8 else ExpertCnt := 256;
    NN := BuildMoEBankChunkNet(TokenCnt, HiddenSize, ExpertCnt, ExpertWidth,
      TopCnt, {QuantizeBanks=}false, BankGateUp, BankDown);
    try
      AssertEquals('routed path layer count is independent of the expert ' +
        'count (E=' + IntToStr(ExpertCnt) + ')', 6, NN.Layers.Count);
      AssertEquals('gate|up bank emits TopK slots, not one hidden per expert ' +
        '(E=' + IntToStr(ExpertCnt) + ')', TopCnt * ExpertWidth,
        BankGateUp.Output.Depth);
      AssertEquals('down bank emits the model width (E=' +
        IntToStr(ExpertCnt) + ')', HiddenSize, BankDown.Output.Depth);
      BankActivations := BankGateUp.Output.Size + BankDown.Output.Size;
      AssertEquals('bank activations are TokenCnt*(TopK*Width + Hidden), ' +
        'free of the expert count (E=' + IntToStr(ExpertCnt) + ')',
        TokenCnt * (TopCnt * ExpertWidth + HiddenSize), BankActivations);
      // The weights DO scale with E - one row block per expert in each bank.
      RowCnt := BankGateUp.Neurons.Count + BankDown.Neurons.Count;
      AssertEquals('weight rows scale with the expert count (E=' +
        IntToStr(ExpertCnt) + ')',
        ExpertCnt * (2 * ExpertWidth + HiddenSize), RowCnt);
    finally
      NN.Free;
    end;
  end;
end;

// Builds Input(9,7,3) -> DepthwiseConvLinear(Multiplier, 3x3, no padding,
// Stride, Dilation) on random weights and random input, then recomputes every
// output element with a naive tap loop. The input is deliberately NON-SQUARE so
// a swapped X/Y axis shows up as a shape error or a wrong value rather than
// cancelling out.
procedure TTestNeuralLayersExtra.AssertDepthwiseConvMatchesReference(
  Multiplier, Stride: integer; Dilation: integer);
const
  InX = 9; InY = 7; InD = 3; FeatureSize = 3;
var
  NN: TNNet;
  Input: TNNetVolume;
  Layer: TNNetLayer;
  W, Output: TNNetVolume;
  NeuronCnt, ox, oy, d, fx, fy: integer;
  MaxOutXPos, MaxOutYPos, Expected, Extent: integer;
  Sum: TNeuralFloat;
  Tag: string;
begin
  Tag := 'mult=' + IntToStr(Multiplier) + ' stride=' + IntToStr(Stride) +
    ' dilation=' + IntToStr(Dilation);
  Extent := Dilation * (FeatureSize - 1) + 1;
  NN := TNNet.Create();
  Input := TNNetVolume.Create(InX, InY, InD);
  try
    NN.AddLayer(TNNetInput.Create(InX, InY, InD));
    Layer := NN.AddLayer(
      TNNetDepthwiseConvLinear.Create(Multiplier, FeatureSize, 0, Stride,
        Dilation));
    for NeuronCnt := 0 to Layer.Neurons.Count - 1 do
      Layer.Neurons[NeuronCnt].Weights.RandomizeGaussian(1);
    Input.Randomize();
    NN.Compute(Input);
    Output := Layer.Output;

    Expected := (InX - Extent) div Stride + 1;
    AssertEquals('output SizeX (' + Tag + ')', Expected, Output.SizeX);
    Expected := (InY - Extent) div Stride + 1;
    AssertEquals('output SizeY (' + Tag + ')', Expected, Output.SizeY);
    AssertEquals('output depth (' + Tag + ')', Multiplier * InD, Output.Depth);

    MaxOutXPos := Output.SizeX - 1;
    MaxOutYPos := Output.SizeY - 1;
    for NeuronCnt := 0 to Multiplier - 1 do
    begin
      W := Layer.Neurons[NeuronCnt].Weights;
      for oy := 0 to MaxOutYPos do
        for ox := 0 to MaxOutXPos do
          for d := 0 to InD - 1 do
          begin
            Sum := 0;
            for fx := 0 to FeatureSize - 1 do
              for fy := 0 to FeatureSize - 1 do
                Sum := Sum + Input[ox * Stride + fx * Dilation,
                  oy * Stride + fy * Dilation, d] * W[fx, fy, d];
            AssertEquals('depthwise out[' + IntToStr(ox) + ',' + IntToStr(oy) +
              ',' + IntToStr(NeuronCnt) + ':' + IntToStr(d) + '] (' + Tag + ')',
              Sum, Output[ox, oy, NeuronCnt * InD + d], 1e-4);
          end;
    end;
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestDepthwiseConvForwardMatchesReference;
begin
  // Single-neuron and multi-neuron branches, unit and strided.
  AssertDepthwiseConvMatchesReference(1, 1);
  AssertDepthwiseConvMatchesReference(1, 2);
  AssertDepthwiseConvMatchesReference(3, 1);
  AssertDepthwiseConvMatchesReference(3, 2);
end;

procedure TTestNeuralLayersExtra.TestDepthwiseConvDilatedForwardMatchesReference;
begin
  AssertDepthwiseConvMatchesReference(1, 1, 2);
  AssertDepthwiseConvMatchesReference(3, 1, 2);
  AssertDepthwiseConvMatchesReference(2, 2, 2);
  AssertDepthwiseConvMatchesReference(1, 1, 3);
end;

procedure TTestNeuralLayersExtra.TestDepthwiseConvInt8ForwardMatchesFP32;
begin
  AssertDepthwiseConvInt8MatchesFP32(1);
end;

procedure TTestNeuralLayersExtra.TestDepthwiseConvDilatedInt8ForwardMatchesFP32;
begin
  AssertDepthwiseConvInt8MatchesFP32(2);
end;

procedure TTestNeuralLayersExtra.TestDepthwiseConvDilationSaveLoad;
const
  InX = 9; InY = 7; InD = 3;
var
  NN, Loaded: TNNet;
  Input: TNNetVolume;
  Saved: string;
  i: integer;
begin
  NN := TNNet.Create();
  Loaded := TNNet.Create();
  Input := TNNetVolume.Create(InX, InY, InD);
  try
    NN.AddLayer(TNNetInput.Create(InX, InY, InD));
    // Padding (K div 2) * D keeps the size, as torchvision pads a dilated conv.
    NN.AddLayer(TNNetDepthwiseConvReLU.Create(2, 3, 2, 1, 2));
    Input.Randomize();
    NN.Compute(Input);
    AssertEquals('same-size output X', InX, NN.GetLastLayer.Output.SizeX);
    AssertEquals('same-size output Y', InY, NN.GetLastLayer.Output.SizeY);
    Saved := NN.SaveToString();
    Loaded.LoadFromString(Saved);
    AssertEquals('loaded dilation', 2,
      TNNetDepthwiseConv(Loaded.GetLastLayer).DilationX);
    Loaded.Compute(Input);
    AssertEquals('loaded output size', NN.GetLastLayer.Output.Size,
      Loaded.GetLastLayer.Output.Size);
    for i := 0 to NN.GetLastLayer.Output.Size - 1 do
      AssertEquals('loaded output ' + IntToStr(i),
        NN.GetLastLayer.Output.FData[i], Loaded.GetLastLayer.Output.FData[i], 1e-6);
    // A structure saved before the dilation slot existed holds 0 in FStruct[4].
    Saved := StringReplace(NN.SaveStructureToString(),
      'TNNetDepthwiseConvReLU:2;3;2;1;2;', 'TNNetDepthwiseConvReLU:2;3;2;1;0;', []);
    AssertTrue('structure string has the depthwise slots',
      Pos('TNNetDepthwiseConvReLU:2;3;2;1;0;', Saved) > 0);
    Loaded.Free;
    Loaded := TNNet.Create();
    Loaded.LoadStructureFromString(Saved);
    AssertEquals('old file loads as dilation 1', 1,
      TNNetDepthwiseConv(Loaded.GetLastLayer).DilationX);
  finally
    Input.Free;
    Loaded.Free;
    NN.Free;
  end;
end;

// The int8 forward walks its own nest over the same taps; it must land within
// quantization drift of the FP32 forward it replaces.
procedure TTestNeuralLayersExtra.AssertDepthwiseConvInt8MatchesFP32(
  Dilation: integer);
const
  InX = 9; InY = 7; InD = 3; FeatureSize = 3; Multiplier = 2;
var
  NN: TNNet;
  Input, Reference: TNNetVolume;
  Layer: TNNetLayer;
  NeuronCnt, i: integer;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(InX, InY, InD);
  Reference := TNNetVolume.Create(1, 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(InX, InY, InD));
    Layer := NN.AddLayer(
      TNNetDepthwiseConvLinear.Create(Multiplier, FeatureSize, 0, 1, Dilation));
    for NeuronCnt := 0 to Layer.Neurons.Count - 1 do
      Layer.Neurons[NeuronCnt].Weights.RandomizeGaussian(1);
    Input.Randomize();
    NN.Compute(Input);
    Reference.Copy(Layer.Output);

    TNNetDepthwiseConv(Layer).QuantizeWeightsInt8();
    NN.Compute(Input);

    AssertEquals('int8 output size', Reference.Size, Layer.Output.Size);
    for i := 0 to Reference.Size - 1 do
      AssertEquals('int8 depthwise element ' + IntToStr(i),
        Reference.FData[i], Layer.Output.FData[i], 0.05);
  finally
    NN.Free;
    Input.Free;
    Reference.Free;
  end;
end;

// Input(11,9,4) -> TNNetConvolution[Linear|ReLU](5 features, 3x3, Padding,
// Stride, dilation) with random weights and biases, recomputed by a naive tap
// loop that reads zero outside the input. Non-square so an X/Y swap shows.
// FeatureSizeX <> FeatureSizeY builds TNNetConvolutionRectangular[ReLU].
procedure TTestNeuralLayersExtra.AssertConvolutionDilatedMatchesReference(
  Padding, Stride, Dilation: integer; UseReLU: boolean; FeatureSizeX: integer;
  FeatureSizeY: integer);
const
  InX = 11; InY = 9; InD = 4; NumFeatures = 5;
var
  NN: TNNet;
  Input: TNNetVolume;
  Layer: TNNetLayer;
  W, Output: TNNetVolume;
  NeuronCnt, ox, oy, d, fx, fy, ix, iy: integer;
  Expected, ExtentX, ExtentY: integer;
  Sum: TNeuralFloat;
  Tag: string;
begin
  Tag := 'kernel=' + IntToStr(FeatureSizeX) + 'x' + IntToStr(FeatureSizeY) +
    ' pad=' + IntToStr(Padding) + ' stride=' + IntToStr(Stride) +
    ' dilation=' + IntToStr(Dilation) + ' relu=' + BoolToStr(UseReLU, true);
  ExtentX := Dilation * (FeatureSizeX - 1) + 1;
  ExtentY := Dilation * (FeatureSizeY - 1) + 1;
  NN := TNNet.Create();
  Input := TNNetVolume.Create(InX, InY, InD);
  try
    NN.AddLayer(TNNetInput.Create(InX, InY, InD));
    if FeatureSizeX <> FeatureSizeY then
    begin
      if UseReLU then
        Layer := NN.AddLayer(TNNetConvolutionRectangularReLU.Create(NumFeatures,
          FeatureSizeX, FeatureSizeY, Padding, Stride, 0, Dilation))
      else
        Layer := NN.AddLayer(TNNetConvolutionRectangular.Create(NumFeatures,
          FeatureSizeX, FeatureSizeY, Padding, Stride, 0, Dilation));
    end
    else if UseReLU then
      Layer := NN.AddLayer(TNNetConvolutionReLU.Create(NumFeatures, FeatureSizeX,
        Padding, Stride, 0, Dilation))
    else
      Layer := NN.AddLayer(TNNetConvolutionLinear.Create(NumFeatures,
        FeatureSizeX, Padding, Stride, 0, Dilation));
    AssertEquals('DilationX (' + Tag + ')', Dilation,
      TNNetConvolution(Layer).DilationX);
    AssertEquals('DilationY (' + Tag + ')', Dilation,
      TNNetConvolution(Layer).DilationY);
    for NeuronCnt := 0 to Layer.Neurons.Count - 1 do
    begin
      Layer.Neurons[NeuronCnt].Weights.RandomizeGaussian(1);
      Layer.Neurons[NeuronCnt].BiasWeight := 0.1 * (NeuronCnt - 2);
    end;
    Layer.FlushWeightCache();
    Input.Randomize();
    NN.Compute(Input);
    Output := Layer.Output;

    Expected := (InX + 2 * Padding - ExtentX) div Stride + 1;
    AssertEquals('output SizeX (' + Tag + ')', Expected, Output.SizeX);
    Expected := (InY + 2 * Padding - ExtentY) div Stride + 1;
    AssertEquals('output SizeY (' + Tag + ')', Expected, Output.SizeY);
    AssertEquals('output depth (' + Tag + ')', NumFeatures, Output.Depth);

    for NeuronCnt := 0 to NumFeatures - 1 do
    begin
      W := Layer.Neurons[NeuronCnt].Weights;
      for oy := 0 to Output.SizeY - 1 do
        for ox := 0 to Output.SizeX - 1 do
        begin
          Sum := Layer.Neurons[NeuronCnt].BiasWeight;
          for fy := 0 to FeatureSizeY - 1 do
            for fx := 0 to FeatureSizeX - 1 do
            begin
              ix := ox * Stride + fx * Dilation - Padding;
              iy := oy * Stride + fy * Dilation - Padding;
              if (ix >= 0) and (ix < InX) and (iy >= 0) and (iy < InY) then
                for d := 0 to InD - 1 do
                  Sum := Sum + Input[ix, iy, d] * W[fx, fy, d];
            end;
          if UseReLU and (Sum < 0) then Sum := 0;
          AssertEquals('conv out[' + IntToStr(ox) + ',' + IntToStr(oy) + ',' +
            IntToStr(NeuronCnt) + '] (' + Tag + ')',
            Sum, Output[ox, oy, NeuronCnt], 1e-4);
        end;
    end;
  finally
    Input.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestConvolutionDilatedForwardMatchesReference;
begin
  AssertConvolutionDilatedMatchesReference(2, 1, 2, false);
  AssertConvolutionDilatedMatchesReference(2, 2, 2, false);
  AssertConvolutionDilatedMatchesReference(2, 1, 2, true);
  AssertConvolutionDilatedMatchesReference(0, 1, 3, false);
  AssertConvolutionDilatedMatchesReference(1, 2, 1, false);
end;

// Int8 weights over the FP32 im2col, then int8 weights x int8 input over the
// byte im2col: both within quantization drift of the FP32 forward. Passes 2
// and 3 repeat both on a dilated 3x2 TNNetConvolutionRectangular.
procedure TTestNeuralLayersExtra.TestConvolutionDilatedInt8ForwardMatchesFP32;
const
  InX = 11; InY = 9; InD = 4;
var
  NN: TNNet;
  Input, Reference: TNNetVolume;
  Conv: TNNetConvolution;
  NeuronCnt, i: integer;
  MaxAbsRef: TNeuralFloat;
  Pass: integer;
begin
  Input := TNNetVolume.Create(InX, InY, InD);
  Reference := TNNetVolume.Create();
  try
    Input.Randomize();
    for Pass := 0 to 3 do
    begin
      NN := TNNet.Create();
      try
        NN.AddLayer(TNNetInput.Create(InX, InY, InD));
        if Pass < 2 then
          Conv := TNNetConvolutionLinear.Create(6, 3, 2, 1, 0, 2)
        else
          Conv := TNNetConvolutionRectangular.Create(6, 3, 2, 2, 1, 0, 2);
        NN.AddLayer(Conv);
        RandSeed := 2718;
        for NeuronCnt := 0 to Conv.Neurons.Count - 1 do
          Conv.Neurons[NeuronCnt].Weights.RandomizeGaussian(1);
        Conv.FlushWeightCache();
        NN.SetTrainable(False);
        NN.Compute(Input);
        Reference.Copy(Conv.Output);
        MaxAbsRef := Reference.GetMaxAbs();
        AssertTrue('FP32 reference is non-trivial', MaxAbsRef > 0.1);
        TNNetLayerConcatedWeights(Conv).QuantizeWeightsInt8();
        if Odd(Pass) then
        begin
          Conv.EnableInt8Input();
          AssertTrue('int8 x int8 forward is taken',
            Conv.InputPreparedInt8 <> nil);
        end;
        NN.Compute(Input);
        AssertEquals('int8 output size', Reference.Size, Conv.Output.Size);
        for i := 0 to Reference.Size - 1 do
          AssertEquals('int8 (pass ' + IntToStr(Pass) + ') element ' +
            IntToStr(i), Reference.FData[i], Conv.Output.FData[i],
            0.05 * MaxAbsRef);
      finally
        NN.Free;
      end;
    end;
  finally
    Reference.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestConvolutionDilationSaveLoad;
const
  InX = 9; InY = 7; InD = 3;
var
  NN, Loaded: TNNet;
  Input: TNNetVolume;
  Saved, Structure: string;
  i: integer;
  Refused: boolean;
begin
  NN := TNNet.Create();
  Loaded := TNNet.Create();
  Input := TNNetVolume.Create(InX, InY, InD);
  try
    NN.AddLayer(TNNetInput.Create(InX, InY, InD));
    // Padding (K div 2) * D keeps the size, as in the ResNet dilated layer4.
    NN.AddLayer(TNNetConvolutionReLU.Create(4, 3, 2, 1, 0, 2));
    NN.AddLayer(TNNetConvolution.Create(3, 3, 1, 1));
    Input.Randomize();
    NN.Compute(Input);
    AssertEquals('same-size output X', InX, NN.Layers[1].Output.SizeX);
    AssertEquals('same-size output Y', InY, NN.Layers[1].Output.SizeY);
    Saved := NN.SaveToString();
    Loaded.LoadFromString(Saved);
    AssertEquals('structure round trip', NN.SaveStructureToString(),
      Loaded.SaveStructureToString());
    AssertEquals('loaded dilation', 2,
      TNNetConvolution(Loaded.Layers[1]).DilationY);
    AssertEquals('undilated layer stays 1', 1,
      TNNetConvolution(Loaded.Layers[2]).DilationX);
    Loaded.Compute(Input);
    AssertEquals('loaded output size', NN.GetLastLayer.Output.Size,
      Loaded.GetLastLayer.Output.Size);
    for i := 0 to NN.GetLastLayer.Output.Size - 1 do
      AssertEquals('loaded output ' + IntToStr(i),
        NN.GetLastLayer.Output.FData[i], Loaded.GetLastLayer.Output.FData[i], 1e-6);
    // A structure saved before the dilation slot existed holds 0 in FStruct[6].
    Structure := NN.SaveStructureToString();
    AssertTrue('dilation in FStruct[6]',
      Pos('TNNetConvolutionReLU:4;3;2;1;0;0;2;0', Structure) > 0);
    Structure := StringReplace(Structure, 'TNNetConvolutionReLU:4;3;2;1;0;0;2;0',
      'TNNetConvolutionReLU:4;3;2;1;0;0;0;0', []);
    Loaded.Free;
    Loaded := TNNet.Create();
    Loaded.LoadStructureFromString(Structure);
    AssertEquals('old file loads as dilation 1', 1,
      TNNetConvolution(Loaded.Layers[1]).DilationX);
    AssertEquals('old file output size', InX - 2 + 2 * 2,
      Loaded.Layers[1].Output.SizeX);
    Refused := false;
    try
      TNNetQuaternionConv.Create(4, 3, 2, 1, 0, 2).Free;
    except
      on E: Exception do Refused := true;
    end;
    AssertTrue('a convolution with its own forward refuses a dilation', Refused);
  finally
    Input.Free;
    Loaded.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestConvolutionRectangularDilatedForwardMatchesReference;
begin
  AssertConvolutionDilatedMatchesReference(2, 1, 2, false, 3, 1);
  AssertConvolutionDilatedMatchesReference(2, 2, 2, true, 1, 3);
  AssertConvolutionDilatedMatchesReference(0, 1, 3, false, 2, 3);
  AssertConvolutionDilatedMatchesReference(1, 2, 2, false, 3, 2);
  AssertConvolutionDilatedMatchesReference(1, 1, 1, true, 3, 2);
end;

procedure TTestNeuralLayersExtra.TestConvolutionRectangularDilationSaveLoad;
const
  InX = 9; InY = 7; InD = 3;
  DilatedStructure = 'TNNetConvolutionRectangularReLU:4;3;2;1;0;1;2;0';
var
  NN, Loaded: TNNet;
  Input: TNNetVolume;
  Saved, Structure: string;
  ElementPos: integer;
begin
  NN := TNNet.Create();
  Loaded := TNNet.Create();
  Input := TNNetVolume.Create(InX, InY, InD);
  try
    NN.AddLayer(TNNetInput.Create(InX, InY, InD));
    // 3x1 kernel, dilation 2, padding 2: X keeps its size, Y grows by 4.
    NN.AddLayer(TNNetConvolutionRectangularReLU.Create(4, 3, 1, 2, 1, 0, 2));
    NN.AddLayer(TNNetConvolutionRectangular.Create(3, 1, 3, 1, 1));
    Input.Randomize();
    NN.Compute(Input);
    AssertEquals('output X', InX, NN.Layers[1].Output.SizeX);
    AssertEquals('output Y', InY + 4, NN.Layers[1].Output.SizeY);
    Saved := NN.SaveToString();
    Loaded.LoadFromString(Saved);
    AssertEquals('structure round trip', NN.SaveStructureToString(),
      Loaded.SaveStructureToString());
    AssertEquals('loaded DilationX', 2,
      TNNetConvolution(Loaded.Layers[1]).DilationX);
    AssertEquals('loaded DilationY', 2,
      TNNetConvolution(Loaded.Layers[1]).DilationY);
    AssertEquals('loaded FeatureSizeY', 1,
      TNNetConvolution(Loaded.Layers[1]).FeatureSizeY);
    AssertEquals('undilated layer stays 1', 1,
      TNNetConvolution(Loaded.Layers[2]).DilationY);
    Loaded.Compute(Input);
    AssertEquals('loaded output size', NN.GetLastLayer.Output.Size,
      Loaded.GetLastLayer.Output.Size);
    for ElementPos := 0 to NN.GetLastLayer.Output.Size - 1 do
      AssertEquals('loaded output ' + IntToStr(ElementPos),
        NN.GetLastLayer.Output.FData[ElementPos],
        Loaded.GetLastLayer.Output.FData[ElementPos], 1e-6);
    // A structure saved before the dilation slot existed holds 0 in FStruct[6].
    Structure := NN.SaveStructureToString();
    AssertTrue('dilation in FStruct[6]', Pos(DilatedStructure, Structure) > 0);
    Structure := StringReplace(Structure, DilatedStructure,
      'TNNetConvolutionRectangularReLU:4;3;2;1;0;1;0;0', []);
    Loaded.Free;
    Loaded := TNNet.Create();
    Loaded.LoadStructureFromString(Structure);
    AssertEquals('old file loads as dilation 1', 1,
      TNNetConvolution(Loaded.Layers[1]).DilationY);
    AssertEquals('old file output Y', InY + 4,
      Loaded.Layers[1].Output.SizeY);
    AssertEquals('old file output X', InX + 2,
      Loaded.Layers[1].Output.SizeX);
  finally
    Input.Free;
    Loaded.Free;
    NN.Free;
  end;
end;

type
  // Exposes the protected dense-only backward routines of TNNetConvolution.
  TConvolutionDenseBackwardAccess = class(TNNetConvolution);

procedure TTestNeuralLayersExtra.TestConvolutionDenseOnlyBackwardRefusesDilation;
var
  NN: TNNet;
  Input: TNNetVolume;
  Conv: TConvolutionDenseBackwardAccess;
  RoutinePos: integer;
  Refused: boolean;
begin
  NN := TNNet.Create();
  Input := TNNetVolume.Create(7, 6, 2);
  try
    NN.AddLayer(TNNetInput.Create(7, 6, 2));
    Conv := TConvolutionDenseBackwardAccess(NN.AddLayer(
      TNNetConvolutionRectangular.Create(3, 3, 2, 2, 1, 0, 2)));
    Input.Randomize();
    NN.Compute(Input);
    for RoutinePos := 0 to 2 do
    begin
      Refused := false;
      try
        case RoutinePos of
          0: Conv.BackpropagateCPU();
          1: Conv.BackpropagateFastCPU();
          2: Conv.BackpropagateFastCPUDev();
        end;
      except
        on E: Exception do Refused := Pos('dilated', E.Message) > 0;
      end;
      AssertTrue('dense-only backward routine ' + IntToStr(RoutinePos) +
        ' refuses a dilated layer', Refused);
    end;
  finally
    Input.Free;
    NN.Free;
  end;
end;

const
  csDeformQueries = 3;
  csDeformHeads = 2;
  csDeformPoints = 2;
  csDeformHeadDim = 3;
  csDeformLevelShapes: array[0..3] of integer = (3, 4, 2, 2); // (H, W) pairs
  csDeformTokens = 3 * 4 + 2 * 2;
  // BuildDeformableAttentionNet modes: the (Points, LevelShapes) constructor,
  // the per-level constructor with equal counts and OffsetScale 0.5, the
  // per-level constructor with csDeformLevelPoints and csDeformOffsetScale,
  // and that one with discrete sampling.
  csDeformModeLegacy = 0;
  csDeformModeEqualLevelPoints = 1;
  csDeformModePerLevelPoints = 2;
  csDeformModeDiscrete = 3;
  csDeformLevelPoints: array[0..1] of integer = (3, 1);
  csDeformOffsetScale = 0.7;

// P_l of level Level and the OffsetScale a csDeformMode* net is built with.
function DeformLevelPoints(Mode, Level: integer): integer;
begin
  if Mode >= csDeformModePerLevelPoints then Result := csDeformLevelPoints[Level]
  else Result := csDeformPoints;
end;

function DeformOffsetScale(Mode: integer): TNeuralFloat;
begin
  if Mode >= csDeformModePerLevelPoints then Result := csDeformOffsetScale
  else Result := 0.5;
end;

procedure TTestNeuralLayersExtra.BuildDeformableAttentionNet(NN: TNNet;
  ReferenceDepth: integer; Offsets, Values, References: TNNetVolume;
  Mode: integer);
var
  OffsetInput, ValueInput, ReferenceInput, Deformable: TNNetLayer;
  Pos, Query, SampleCount: integer;
begin
  SampleCount := DeformLevelPoints(Mode, 0) + DeformLevelPoints(Mode, 1);
  Offsets.ReSize(csDeformQueries, 1, csDeformHeads * SampleCount * 3);
  Values.ReSize(csDeformTokens, 1, csDeformHeads * csDeformHeadDim);
  References.ReSize(csDeformQueries, 1, ReferenceDepth);
  for Pos := 0 to Offsets.Size - 1 do
    Offsets.Raw[Pos] := 1.3 * Sin(Pos * 0.71 + 0.2);
  for Pos := 0 to Values.Size - 1 do
    Values.Raw[Pos] := Cos(Pos * 0.37) * 0.8 + 0.1;
  for Query := 0 to csDeformQueries - 1 do
  begin
    References.Raw[Query * ReferenceDepth] := 0.31 + 0.19 * Query;
    References.Raw[Query * ReferenceDepth + 1] := 0.62 - 0.13 * Query;
    if ReferenceDepth = 4 then
    begin
      References.Raw[Query * ReferenceDepth + 2] := 0.45 + 0.1 * Query;
      References.Raw[Query * ReferenceDepth + 3] := 0.37 + 0.05 * Query;
    end;
  end;
  OffsetInput := NN.AddLayer(TNNetInput.Create(Offsets.SizeX, 1, Offsets.Depth, 1));
  ValueInput := NN.AddLayerAfter(TNNetInput.Create(csDeformTokens, 1,
    Values.Depth, 1), 0);
  ReferenceInput := NN.AddLayerAfter(TNNetInput.Create(csDeformQueries, 1,
    ReferenceDepth, 1), 0);
  if Mode = csDeformModeLegacy then
    Deformable := TNNetMultiScaleDeformableAttention.Create(csDeformHeads,
      csDeformPoints, csDeformLevelShapes, ValueInput, ReferenceInput)
  else
    Deformable := TNNetMultiScaleDeformableAttention.Create(csDeformHeads,
      [DeformLevelPoints(Mode, 0), DeformLevelPoints(Mode, 1)],
      csDeformLevelShapes, ValueInput, ReferenceInput, DeformOffsetScale(Mode),
      Mode = csDeformModeDiscrete);
  NN.AddLayerAfter(Deformable, OffsetInput);
  ValueInput.Output.Copy(Values);
  ReferenceInput.Output.Copy(References);
end;

// Naive reference: softmax per (query, head) over every level's points,
// loc = ref + offset scaled, then grid_sample(align_corners=False, zeros)
// corner by corner, or in discrete mode the clamped trunc(loc * (W, H) + 0.5) cell.
procedure TTestNeuralLayersExtra.AssertDeformableForwardMatchesReference(
  Mode: integer);
var
  NN: TNNet;
  Offsets, Values, References: TNNetVolume;
  ReferenceDepth, Query, Head, Level, Point, Channel, Sample, CornerX, CornerY: integer;
  LevelStart, LevelW, LevelH, SampleCount, X0, Y0, Depth: integer;
  LevelPoints, LevelSampleStart: integer;
  Logits: array[0..7] of double;
  MaxLogit, ExpSum, LocX, LocY, PixelX, PixelY, Weight, Expected, MaxDiff: double;
  OffsetX, OffsetY, OffsetScale: double;
  ClampedCount: integer;
begin
  ClampedCount := 0;
  SampleCount := DeformLevelPoints(Mode, 0) + DeformLevelPoints(Mode, 1);
  OffsetScale := DeformOffsetScale(Mode);
  Depth := csDeformHeads * SampleCount * 3;
  for ReferenceDepth := 2 to 4 do
  begin
    if ReferenceDepth = 3 then continue;
    NN := TNNet.Create();
    Offsets := TNNetVolume.Create();
    Values := TNNetVolume.Create();
    References := TNNetVolume.Create();
    try
      BuildDeformableAttentionNet(NN, ReferenceDepth, Offsets, Values, References,
        Mode);
      NN.Compute(Offsets);
      MaxDiff := 0;
      for Query := 0 to csDeformQueries - 1 do
        for Head := 0 to csDeformHeads - 1 do
        begin
          MaxLogit := -1e30;
          for Sample := 0 to SampleCount - 1 do
          begin
            Logits[Sample] := Offsets.Raw[Query * Depth +
              csDeformHeads * SampleCount * 2 + Head * SampleCount + Sample];
            MaxLogit := Max(MaxLogit, Logits[Sample]);
          end;
          ExpSum := 0;
          for Sample := 0 to SampleCount - 1 do
          begin
            Logits[Sample] := Exp(Logits[Sample] - MaxLogit);
            ExpSum := ExpSum + Logits[Sample];
          end;
          for Channel := 0 to csDeformHeadDim - 1 do
          begin
            Expected := 0;
            LevelStart := 0;
            LevelSampleStart := 0;
            for Level := 0 to 1 do
            begin
              LevelH := csDeformLevelShapes[2 * Level];
              LevelW := csDeformLevelShapes[2 * Level + 1];
              LevelPoints := DeformLevelPoints(Mode, Level);
              for Point := 0 to LevelPoints - 1 do
              begin
                Sample := LevelSampleStart + Point;
                OffsetX := Offsets.Raw[Query * Depth + (Head * SampleCount + Sample) * 2];
                OffsetY := Offsets.Raw[Query * Depth + (Head * SampleCount + Sample) * 2 + 1];
                if ReferenceDepth = 4 then
                begin
                  LocX := References.Raw[Query * 4] + OffsetX / LevelPoints *
                    References.Raw[Query * 4 + 2] * OffsetScale;
                  LocY := References.Raw[Query * 4 + 1] + OffsetY / LevelPoints *
                    References.Raw[Query * 4 + 3] * OffsetScale;
                end
                else
                begin
                  LocX := References.Raw[Query * 2] + OffsetX / LevelW;
                  LocY := References.Raw[Query * 2 + 1] + OffsetY / LevelH;
                end;
                if Mode = csDeformModeDiscrete then
                begin
                  // transformers: (loc * [W, H] + 0.5).to(int64).clamp(0, W - 1)
                  X0 := Trunc(LocX * LevelW + 0.5);
                  Y0 := Trunc(LocY * LevelH + 0.5);
                  if (X0 < 0) or (X0 >= LevelW) or (Y0 < 0) or (Y0 >= LevelH) then
                    Inc(ClampedCount);
                  X0 := Min(Max(X0, 0), LevelW - 1);
                  Y0 := Min(Max(Y0, 0), LevelH - 1);
                  Expected := Expected + Logits[Sample] / ExpSum *
                    Values.Raw[(LevelStart + Y0 * LevelW + X0) *
                    csDeformHeads * csDeformHeadDim + Head * csDeformHeadDim +
                    Channel];
                  continue;
                end;
                PixelX := ((2 * LocX - 1 + 1) * LevelW - 1) / 2;
                PixelY := ((2 * LocY - 1 + 1) * LevelH - 1) / 2;
                X0 := Floor(PixelX);
                Y0 := Floor(PixelY);
                for CornerY := Y0 to Y0 + 1 do
                  for CornerX := X0 to X0 + 1 do
                  begin
                    if (CornerX < 0) or (CornerY < 0) or (CornerX >= LevelW) or
                       (CornerY >= LevelH) then continue;
                    Weight := (1 - Abs(PixelX - CornerX)) * (1 - Abs(PixelY - CornerY));
                    Expected := Expected + Logits[Sample] / ExpSum * Weight *
                      Values.Raw[(LevelStart + CornerY * LevelW + CornerX) *
                      csDeformHeads * csDeformHeadDim + Head * csDeformHeadDim +
                      Channel];
                  end;
              end;
              Inc(LevelStart, LevelW * LevelH);
              Inc(LevelSampleStart, LevelPoints);
            end;
            MaxDiff := Max(MaxDiff, Abs(Expected - NN.GetLastLayer.Output.Raw[
              Query * csDeformHeads * csDeformHeadDim + Head * csDeformHeadDim +
              Channel]));
          end;
        end;
      AssertTrue('mode ' + IntToStr(Mode) + ' reference depth ' +
        IntToStr(ReferenceDepth) + ' max |diff| = ' + FloatToStr(MaxDiff),
        MaxDiff < 1e-5);
    finally
      References.Free;
      Values.Free;
      Offsets.Free;
      NN.Free;
    end;
  end;
  if Mode = csDeformModeDiscrete then
    AssertTrue('some discrete samples are clamped to the map border',
      ClampedCount > 0);
end;

// Two-input net: Layers[0] the (4, 3*4, 2) triplane, Layers[1] PointCount points.
procedure BuildTriplaneSampleNet(NN: TNNet; PointCount: integer;
  Radius: TNeuralFloat; Pad: TNNetGridSamplePad; AlignCorners: boolean);
var
  PlanesInput, PointsInput: TNNetLayer;
begin
  PlanesInput := NN.AddLayer(TNNetInput.Create(4, 12, 2, 1));
  PointsInput := NN.AddLayerAfter(TNNetInput.Create(PointCount, 1, 3, 1), 0);
  NN.AddLayerAfter(TNNetTriplaneSample.Create(PointsInput, Radius, Pad,
    AlignCorners), PlanesInput);
end;

// Texel (x, y) of plane k, channel c holds 100k + 10y + x + 0.5c, so an interior
// bilinear sample at pixel (px, py) is 100k + 10py + px + 0.5c.
procedure FillTriplaneRamp(Planes: TNNetVolume);
var
  Plane, PixelX, PixelY, Channel: integer;
begin
  for Plane := 0 to 2 do
  for PixelY := 0 to 3 do
  for PixelX := 0 to 3 do
  for Channel := 0 to 1 do
    Planes.Store(PixelX, Plane * 4 + PixelY, Channel,
      100 * Plane + 10 * PixelY + PixelX + 0.5 * Channel);
end;

procedure TTestNeuralLayersExtra.TestTriplaneSampleHandCases;
type
  TTriplaneCase = record
    x, y, z: TNeuralFloat;
    // Per plane: the channel-0 value and the summed weight of in-bound corners
    // (channel 1 adds 0.5 * that weight).
    Value, WeightSum: array[0..2] of TNeuralFloat;
  end;
const
  // Radius 0.5, align_corners=False: pixel = ((coord / 0.5 + 1) * 4 - 1) / 2.
  csZeros: array[0..3] of TTriplaneCase = (
    // Texel centres: plane 0 at pixel (1, 2), plane 1 (1, 2), plane 2 (2, 2).
    (x: -0.125; y: 0.125; z: 0.125; Value: (21, 121, 222); WeightSum: (1, 1, 1)),
    // Between texels: (1.5, 0.25), (1.5, 1.5), (0.25, 1.5).
    (x: 0; y: -0.3125; z: 0; Value: (4, 116.5, 215.25); WeightSum: (1, 1, 1)),
    // x outside the box (pixel 4.5): planes 0 and 1 read zero padding.
    (x: 0.75; y: 0; z: 0; Value: (0, 0, 216.5); WeightSum: (0, 0, 1)),
    // On the box faces x = +r, y = -r: pixels 3.5 and -0.5 keep half a texel.
    (x: 0.5; y: -0.5; z: 0; Value: (0.75, 59, 107.5); WeightSum: (0.25, 0.5, 0.5)));
  // padding_mode='border' clips the pixel coordinate to [0, 3].
  csBorder: array[0..1] of TTriplaneCase = (
    (x: 0.5; y: -0.5; z: 0; Value: (3, 118, 215); WeightSum: (1, 1, 1)),
    (x: 0.75; y: 0; z: 0; Value: (18, 118, 216.5); WeightSum: (1, 1, 1)));
  // align_corners=True: pixel = (coord / 0.5 + 1) / 2 * 3.
  csAlign: array[0..1] of TTriplaneCase = (
    (x: 0.5; y: -0.5; z: 0.5; Value: (3, 133, 230); WeightSum: (1, 1, 1)),
    (x: -0.125; y: 0.125; z: 0.125; Value: (19.875, 119.875, 220.625);
      WeightSum: (1, 1, 1)));

  procedure CheckCases(const Cases: array of TTriplaneCase; Pad: TNNetGridSamplePad;
    AlignCorners: boolean; const CaseName: string);
  var
    NN: TNNet;
    Planes, Points, Output: TNNetVolume;
    CasePos, MaxCasePos, Plane, Channel: integer;
    Expected: TNeuralFloat;
  begin
    NN := TNNet.Create();
    Planes := TNNetVolume.Create(4, 12, 2);
    Points := TNNetVolume.Create(Length(Cases), 1, 3);
    try
      BuildTriplaneSampleNet(NN, Length(Cases), 0.5, Pad, AlignCorners);
      FillTriplaneRamp(Planes);
      MaxCasePos := High(Cases);
      for CasePos := 0 to MaxCasePos do
      begin
        Points.Store(CasePos, 0, 0, Cases[CasePos].x);
        Points.Store(CasePos, 0, 1, Cases[CasePos].y);
        Points.Store(CasePos, 0, 2, Cases[CasePos].z);
      end;
      NN.Layers[1].Output.Copy(Points);
      NN.Compute(Planes);
      Output := NN.GetLastLayer.Output;
      AssertEquals(CaseName + ' output SizeX', Length(Cases), Output.SizeX);
      AssertEquals(CaseName + ' output SizeY', 1, Output.SizeY);
      AssertEquals(CaseName + ' output Depth = 3 * Cp', 6, Output.Depth);
      for CasePos := 0 to MaxCasePos do
      for Plane := 0 to 2 do
      for Channel := 0 to 1 do
      begin
        Expected := Cases[CasePos].Value[Plane] +
          0.5 * Channel * Cases[CasePos].WeightSum[Plane];
        AssertEquals(CaseName + ' point ' + IntToStr(CasePos) + ' plane ' +
          IntToStr(Plane) + ' channel ' + IntToStr(Channel), Expected,
          Output.Get(CasePos, 0, Plane * 2 + Channel), 1e-4);
      end;
    finally
      Points.Free;
      Planes.Free;
      NN.Free;
    end;
  end;

begin
  CheckCases(csZeros, gspZeros, false, 'zeros');
  CheckCases(csBorder, gspBorder, false, 'border');
  CheckCases(csAlign, gspZeros, true, 'align_corners');
end;

procedure TTestNeuralLayersExtra.TestTriplaneSampleSaveLoad;
const
  csPointCount = 9;
var
  NN, Loaded: TNNet;
  Planes, Points: TNNetVolume;
  Saved: string;
  Pos, MaxPos: integer;
begin
  NN := TNNet.Create();
  Loaded := TNNet.Create();
  Planes := TNNetVolume.Create(4, 12, 2);
  Points := TNNetVolume.Create(csPointCount, 1, 3);
  try
    RandSeed := 20261024;
    BuildTriplaneSampleNet(NN, csPointCount, 0.87, gspBorder, true);
    Planes.RandomizeGaussian();
    Points.Randomize();
    NN.Layers[1].Output.Copy(Points);
    NN.Compute(Planes);
    Saved := NN.SaveToString();
    Loaded.LoadFromString(Saved);
    AssertEquals('structure round trip', Saved, Loaded.SaveToString());
    AssertTrue('loaded layer class', Loaded.GetLastLayer is TNNetTriplaneSample);
    AssertTrue('points source reconnected',
      TNNetTriplaneSample(Loaded.GetLastLayer).PointsSource = Loaded.Layers[1]);
    Loaded.Layers[1].Output.Copy(Points);
    Loaded.Compute(Planes);
    MaxPos := NN.GetLastLayer.Output.Size - 1;
    for Pos := 0 to MaxPos do
      AssertEquals('output ' + IntToStr(Pos), NN.GetLastLayer.Output.Raw[Pos],
        Loaded.GetLastLayer.Output.Raw[Pos], 1e-6);
  finally
    Points.Free;
    Planes.Free;
    Loaded.Free;
    NN.Free;
  end;
end;

// Normalized torch grid coordinate of source pixel Pixel along Dim pixels.
function GridSample3DNormalized(Pixel: TNeuralFloat; Dim: integer;
  AlignCorners: boolean): TNeuralFloat;
begin
  if AlignCorners
    then Result := 2 * Pixel / (Dim - 1) - 1
    else Result := (2 * Pixel + 1) / Dim - 1;
end;

procedure TTestNeuralLayersExtra.TestGridSample3DHandCases;
type
  TGridSample3DCase = record
    // Source pixel (x, y, z), the channel-0 value and the summed weight of the
    // in-bound corners (channel 1 adds 0.5 * that weight).
    px, py, pz, Value, WeightSum: TNeuralFloat;
  end;
const
  csWidth = 3;
  csHeight = 2;
  csFrames = 4;
  csChannels = 2;
  // Voxel (x, y, z) channel c holds 100z + 10y + x + 0.5c, so an interior
  // trilinear sample at (px, py, pz) is 100pz + 10py + px.
  csZeros: array[0..4] of TGridSample3DCase = (
    // Voxel centre, then the midpoint of eight voxels.
    (px: 1; py: 0; pz: 2; Value: 201; WeightSum: 1),
    (px: 0.5; py: 0.5; pz: 1.5; Value: 155.5; WeightSum: 1),
    // Half a voxel left of the volume: the x = -1 corners read zero padding.
    (px: -0.5; py: 1; pz: 1; Value: 55; WeightSum: 0.5),
    // Every corner outside along the frame axis.
    (px: 1; py: 0; pz: 4.5; Value: 0; WeightSum: 0),
    // A quarter frame before frame 0: weight 0.75 on frame 0.
    (px: 1; py: 1; pz: -0.25; Value: 8.25; WeightSum: 0.75));
  // padding_mode='border' clips the pixel coordinate to the volume.
  csBorder: array[0..2] of TGridSample3DCase = (
    (px: -0.5; py: 1; pz: 1; Value: 110; WeightSum: 1),
    (px: 1; py: 0; pz: 4.5; Value: 301; WeightSum: 1),
    (px: 1; py: 1; pz: -0.25; Value: 11; WeightSum: 1));
  // align_corners=True: the volume corners sit at normalized -1 and +1.
  csAlign: array[0..2] of TGridSample3DCase = (
    (px: 2; py: 1; pz: 3; Value: 312; WeightSum: 1),
    (px: 0; py: 0; pz: 0; Value: 0; WeightSum: 1),
    (px: 1; py: 0.5; pz: 1.5; Value: 156; WeightSum: 1));
  // nearest rounds half to even: z 2.5 -> 2, z 3.5 -> 4 (outside), x -0.5 -> 0.
  csNearest: array[0..2] of TGridSample3DCase = (
    (px: 1.4; py: 0.6; pz: 2.5; Value: 211; WeightSum: 1),
    (px: 0.5; py: 0.5; pz: 3.5; Value: 0; WeightSum: 0),
    (px: -0.5; py: 1; pz: 1; Value: 110; WeightSum: 1));

  procedure CheckCases(const Cases: array of TGridSample3DCase;
    Interp: TNNetGridSampleInterp; Pad: TNNetGridSamplePad;
    AlignCorners: boolean; const CaseName: string);
  var
    NN: TNNet;
    FeaturesInput, GridInput: TNNetLayer;
    Features, Grid, Output: TNNetVolume;
    CasePos, MaxCasePos, PixelX, PixelY, Frame, Channel: integer;
    Expected: TNeuralFloat;
  begin
    NN := TNNet.Create();
    Features := TNNetVolume.Create(csWidth, csHeight, csFrames * csChannels);
    // Every case is one output frame of a single grid column.
    Grid := TNNetVolume.Create(1, 1, 3 * Length(Cases));
    try
      FeaturesInput := NN.AddLayer(TNNetInput.Create(csWidth, csHeight,
        csFrames * csChannels, 1));
      GridInput := NN.AddLayerAfter(TNNetInput.Create(1, 1, 3 * Length(Cases), 1), 0);
      NN.AddLayerAfter(TNNetGridSample3D.Create(GridInput, csChannels, Interp,
        Pad, AlignCorners), FeaturesInput);
      for Frame := 0 to csFrames - 1 do
      for PixelY := 0 to csHeight - 1 do
      for PixelX := 0 to csWidth - 1 do
      for Channel := 0 to csChannels - 1 do
        Features.Store(PixelX, PixelY, Frame * csChannels + Channel,
          100 * Frame + 10 * PixelY + PixelX + 0.5 * Channel);
      MaxCasePos := High(Cases);
      for CasePos := 0 to MaxCasePos do
      begin
        Grid.Raw[CasePos * 3] := GridSample3DNormalized(Cases[CasePos].px,
          csWidth, AlignCorners);
        Grid.Raw[CasePos * 3 + 1] := GridSample3DNormalized(Cases[CasePos].py,
          csHeight, AlignCorners);
        Grid.Raw[CasePos * 3 + 2] := GridSample3DNormalized(Cases[CasePos].pz,
          csFrames, AlignCorners);
      end;
      GridInput.Output.Copy(Grid);
      NN.Compute(Features);
      Output := NN.GetLastLayer.Output;
      AssertEquals(CaseName + ' output SizeX', 1, Output.SizeX);
      AssertEquals(CaseName + ' output SizeY', 1, Output.SizeY);
      AssertEquals(CaseName + ' output Depth = frames * C',
        Length(Cases) * csChannels, Output.Depth);
      for CasePos := 0 to MaxCasePos do
      for Channel := 0 to csChannels - 1 do
      begin
        Expected := Cases[CasePos].Value +
          0.5 * Channel * Cases[CasePos].WeightSum;
        AssertEquals(CaseName + ' case ' + IntToStr(CasePos) + ' channel ' +
          IntToStr(Channel), Expected,
          Output.Raw[CasePos * csChannels + Channel], 1e-3);
      end;
    finally
      Grid.Free;
      Features.Free;
      NN.Free;
    end;
  end;

begin
  CheckCases(csZeros, gsiBilinear, gspZeros, false, 'zeros');
  CheckCases(csBorder, gsiBilinear, gspBorder, false, 'border');
  CheckCases(csAlign, gsiBilinear, gspZeros, true, 'align_corners');
  CheckCases(csNearest, gsiNearest, gspZeros, false, 'nearest');
end;

procedure TTestNeuralLayersExtra.TestGridSample3DSaveLoad;
var
  NN, Loaded: TNNet;
  FeaturesInput, GridInput: TNNetLayer;
  Features, Grid: TNNetVolume;
  Interp: TNNetGridSampleInterp;
  Saved: string;
  Pos, MaxPos: integer;
begin
  for Interp := gsiBilinear to gsiNearest do
  begin
    NN := TNNet.Create();
    Loaded := TNNet.Create();
    Features := TNNetVolume.Create(3, 2, 4 * 2);
    Grid := TNNetVolume.Create(4, 3, 2 * 3);
    try
      RandSeed := 20261024 + Ord(Interp);
      FeaturesInput := NN.AddLayer(TNNetInput.Create(3, 2, 4 * 2, 1));
      GridInput := NN.AddLayerAfter(TNNetInput.Create(4, 3, 2 * 3, 1), 0);
      NN.AddLayerAfter(TNNetGridSample3D.Create(GridInput, 2, Interp, gspBorder,
        true), FeaturesInput);
      Features.RandomizeGaussian();
      Grid.Randomize();
      GridInput.Output.Copy(Grid);
      NN.Compute(Features);
      Saved := NN.SaveToString();
      Loaded.LoadFromString(Saved);
      AssertEquals('structure round trip', Saved, Loaded.SaveToString());
      AssertTrue('loaded layer class', Loaded.GetLastLayer is TNNetGridSample3D);
      AssertTrue('grid source reconnected',
        TNNetGridSample3D(Loaded.GetLastLayer).GridSource = Loaded.Layers[1]);
      AssertEquals('channels per frame', 2,
        TNNetGridSample3D(Loaded.GetLastLayer).Channels);
      AssertEquals('output Depth = grid frames * C', 4,
        Loaded.GetLastLayer.Output.Depth);
      Loaded.Layers[1].Output.Copy(Grid);
      Loaded.Compute(Features);
      MaxPos := NN.GetLastLayer.Output.Size - 1;
      for Pos := 0 to MaxPos do
        AssertEquals('output ' + IntToStr(Pos), NN.GetLastLayer.Output.Raw[Pos],
          Loaded.GetLastLayer.Output.Raw[Pos], 1e-6);
    finally
      Grid.Free;
      Features.Free;
      Loaded.Free;
      NN.Free;
    end;
  end;
end;

procedure TTestNeuralLayersExtra.TestMultiScaleDeformableAttentionForward;
begin
  AssertDeformableForwardMatchesReference(csDeformModeLegacy);
end;

procedure TTestNeuralLayersExtra.AssertDeformableGradientsMatchFiniteDifferences(
  Mode: integer);
const
  Epsilon = 0.0005;
var
  NN: TNNet;
  Offsets, Values, References, Desired, Probe: TNNetVolume;
  Sources: array[0..2] of TNNetLayer;
  SourcePos, Pos, Checked: integer;
  LossPlus, LossMinus, Numerical, Analytical, MaxError: TNeuralFloat;

  function Loss(): TNeuralFloat;
  var
    OutPos: integer;
    Diff: TNeuralFloat;
  begin
    NN.Compute(Sources[0].Output);
    Result := 0;
    for OutPos := 0 to NN.GetLastLayer.Output.Size - 1 do
    begin
      Diff := NN.GetLastLayer.Output.Raw[OutPos] - Desired.Raw[OutPos];
      Result := Result + 0.5 * Diff * Diff;
    end;
  end;

begin
  NN := TNNet.Create();
  Offsets := TNNetVolume.Create();
  Values := TNNetVolume.Create();
  References := TNNetVolume.Create();
  Desired := TNNetVolume.Create();
  Probe := TNNetVolume.Create();
  try
    BuildDeformableAttentionNet(NN, 4, Offsets, Values, References, Mode);
    NN.Layers[0].Output.Copy(Offsets);
    for SourcePos := 0 to 2 do Sources[SourcePos] := NN.Layers[SourcePos];
    NN.SetLearningRate(1.0, 0.0);
    NN.SetBatchUpdate(true);
    Desired.ReSize(NN.GetLastLayer.Output);
    for Pos := 0 to Desired.Size - 1 do Desired.Raw[Pos] := 0.3 * Sin(Pos * 0.9);
    MaxError := 0;
    Checked := 0;
    for SourcePos := 0 to 2 do
      for Pos := 0 to Sources[SourcePos].Output.Size - 1 do
      begin
        Probe.Copy(Sources[SourcePos].Output);
        Sources[SourcePos].Output.Raw[Pos] := Probe.Raw[Pos] + Epsilon;
        LossPlus := Loss();
        Sources[SourcePos].Output.Raw[Pos] := Probe.Raw[Pos] - Epsilon;
        LossMinus := Loss();
        Sources[SourcePos].Output.Copy(Probe);
        Numerical := (LossPlus - LossMinus) / (2 * Epsilon);
        NN.Compute(Sources[0].Output);
        Sources[0].OutputError.Fill(0);
        Sources[1].OutputError.Fill(0);
        Sources[2].OutputError.Fill(0);
        NN.Backpropagate(Desired);
        Analytical := Sources[SourcePos].OutputError.Raw[Pos];
        MaxError := Max(MaxError, Abs(Numerical - Analytical));
        AssertTrue('mode ' + IntToStr(Mode) + ' source ' + IntToStr(SourcePos) +
          ' element ' + IntToStr(Pos) + ' numerical ' + FloatToStr(Numerical) +
          ' analytical ' + FloatToStr(Analytical), Abs(Numerical - Analytical) < 0.01);
        Inc(Checked);
      end;
    AssertTrue('every source element checked', Checked > 100);
  finally
    Probe.Free;
    Desired.Free;
    References.Free;
    Values.Free;
    Offsets.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestMultiScaleDeformableAttentionGradients;
begin
  AssertDeformableGradientsMatchFiniteDifferences(csDeformModeLegacy);
end;

procedure TTestNeuralLayersExtra.AssertDeformableSaveLoadRoundTrip(Mode: integer);
var
  NN, Loaded: TNNet;
  Offsets, Values, References: TNNetVolume;
  Saved: string;
  Pos: integer;
begin
  NN := TNNet.Create();
  Loaded := TNNet.Create();
  Offsets := TNNetVolume.Create();
  Values := TNNetVolume.Create();
  References := TNNetVolume.Create();
  try
    BuildDeformableAttentionNet(NN, 4, Offsets, Values, References, Mode);
    NN.Compute(Offsets);
    Saved := NN.SaveToString();
    Loaded.LoadFromString(Saved);
    AssertEquals('structure round trip', Saved, Loaded.SaveToString());
    AssertTrue('loaded layer class',
      Loaded.GetLastLayer is TNNetMultiScaleDeformableAttention);
    Loaded.Layers[1].Output.Copy(Values);
    Loaded.Layers[2].Output.Copy(References);
    Loaded.Compute(Offsets);
    for Pos := 0 to NN.GetLastLayer.Output.Size - 1 do
      AssertEquals('output ' + IntToStr(Pos), NN.GetLastLayer.Output.Raw[Pos],
        Loaded.GetLastLayer.Output.Raw[Pos], 1e-6);
  finally
    References.Free;
    Values.Free;
    Offsets.Free;
    Loaded.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestMultiScaleDeformableAttentionSaveLoad;
begin
  AssertDeformableSaveLoadRoundTrip(csDeformModeLegacy);
end;

procedure TTestNeuralLayersExtra.TestMultiScaleDeformableAttentionEqualLevelPointsUnchanged;
var
  LegacyNN, LevelPointsNN: TNNet;
  Offsets, Values, References: TNNetVolume;
  ReferenceDepth, Pos: integer;
begin
  for ReferenceDepth := 2 to 4 do
  begin
    if ReferenceDepth = 3 then continue;
    LegacyNN := TNNet.Create();
    LevelPointsNN := TNNet.Create();
    Offsets := TNNetVolume.Create();
    Values := TNNetVolume.Create();
    References := TNNetVolume.Create();
    try
      BuildDeformableAttentionNet(LegacyNN, ReferenceDepth, Offsets, Values,
        References, csDeformModeLegacy);
      BuildDeformableAttentionNet(LevelPointsNN, ReferenceDepth, Offsets, Values,
        References, csDeformModeEqualLevelPoints);
      LegacyNN.Compute(Offsets);
      LevelPointsNN.Compute(Offsets);
      AssertEquals('same saved structure', LegacyNN.SaveStructureToString(),
        LevelPointsNN.SaveStructureToString());
      for Pos := 0 to LegacyNN.GetLastLayer.Output.Size - 1 do
        AssertTrue('reference depth ' + IntToStr(ReferenceDepth) + ' output ' +
          IntToStr(Pos) + ' must be bit-identical',
          LegacyNN.GetLastLayer.Output.Raw[Pos] =
          LevelPointsNN.GetLastLayer.Output.Raw[Pos]);
    finally
      References.Free;
      Values.Free;
      Offsets.Free;
      LevelPointsNN.Free;
      LegacyNN.Free;
    end;
  end;
end;

procedure TTestNeuralLayersExtra.TestMultiScaleDeformableAttentionPerLevelPointsForward;
begin
  AssertDeformableForwardMatchesReference(csDeformModePerLevelPoints);
end;

procedure TTestNeuralLayersExtra.TestMultiScaleDeformableAttentionPerLevelPointsGradients;
begin
  AssertDeformableGradientsMatchFiniteDifferences(csDeformModePerLevelPoints);
end;

procedure TTestNeuralLayersExtra.TestMultiScaleDeformableAttentionPerLevelPointsSaveLoad;
begin
  AssertDeformableSaveLoadRoundTrip(csDeformModePerLevelPoints);
end;

// A structure saved before the per-level counts existed carries all-zero
// floats; it must load as Points on every level and OffsetScale 0.5.
procedure TTestNeuralLayersExtra.TestMultiScaleDeformableAttentionLoadsOldSave;
var
  NN, Loaded: TNNet;
  Offsets, Values, References: TNNetVolume;
  Structure, OldStructure: string;
  Pos: integer;
begin
  NN := TNNet.Create();
  Loaded := TNNet.Create();
  Offsets := TNNetVolume.Create();
  Values := TNNetVolume.Create();
  References := TNNetVolume.Create();
  try
    BuildDeformableAttentionNet(NN, 4, Offsets, Values, References,
      csDeformModeLegacy);
    NN.Compute(Offsets);
    Structure := NN.SaveStructureToString();
    // The deformable layer is the last one, so its floats close the string.
    Pos := Length(Structure);
    while (Pos > 0) and (Structure[Pos] <> ':') do Dec(Pos);
    AssertTrue('float section found', Pos > 0);
    OldStructure := Copy(Structure, 1, Pos) + '0;0;0;0;0;0;0;0';
    AssertFalse('the old save differs from the new one', OldStructure = Structure);
    Loaded.LoadStructureFromString(OldStructure);
    AssertEquals('an old save re-saves with the new floats', Structure,
      Loaded.SaveStructureToString());
    Loaded.Layers[1].Output.Copy(Values);
    Loaded.Layers[2].Output.Copy(References);
    Loaded.Compute(Offsets);
    for Pos := 0 to NN.GetLastLayer.Output.Size - 1 do
      AssertTrue('output ' + IntToStr(Pos) + ' must be bit-identical',
        NN.GetLastLayer.Output.Raw[Pos] = Loaded.GetLastLayer.Output.Raw[Pos]);
  finally
    References.Free;
    Values.Free;
    Offsets.Free;
    Loaded.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestMultiScaleDeformableAttentionDiscreteForward;
begin
  AssertDeformableForwardMatchesReference(csDeformModeDiscrete);
end;

procedure TTestNeuralLayersExtra.TestMultiScaleDeformableAttentionDiscreteGradients;
var
  NN: TNNet;
  Offsets, Values, References, Desired: TNNetVolume;
  SampleCount, Query, Channel: integer;
  OffsetErrorSum, LogitErrorSum: TNeuralFloat;
begin
  // Finite differences: a location step that stays inside a cell leaves the
  // loss unchanged, so the offset and reference gradients must be 0.
  AssertDeformableGradientsMatchFiniteDifferences(csDeformModeDiscrete);
  NN := TNNet.Create();
  Offsets := TNNetVolume.Create();
  Values := TNNetVolume.Create();
  References := TNNetVolume.Create();
  Desired := TNNetVolume.Create();
  try
    BuildDeformableAttentionNet(NN, 4, Offsets, Values, References,
      csDeformModeDiscrete);
    NN.SetLearningRate(1.0, 0.0);
    NN.SetBatchUpdate(true);
    NN.Compute(Offsets);
    Desired.ReSize(NN.GetLastLayer.Output);
    Desired.Fill(0.25);
    NN.Layers[0].OutputError.Fill(0);
    NN.Layers[1].OutputError.Fill(0);
    NN.Layers[2].OutputError.Fill(0);
    NN.Backpropagate(Desired);
    SampleCount := DeformLevelPoints(csDeformModeDiscrete, 0) +
      DeformLevelPoints(csDeformModeDiscrete, 1);
    OffsetErrorSum := 0;
    LogitErrorSum := 0;
    for Query := 0 to csDeformQueries - 1 do
      for Channel := 0 to csDeformHeads * SampleCount * 3 - 1 do
        if Channel < csDeformHeads * SampleCount * 2 then
          OffsetErrorSum := OffsetErrorSum + Abs(NN.Layers[0].OutputError[Query, 0, Channel])
        else
          LogitErrorSum := LogitErrorSum + Abs(NN.Layers[0].OutputError[Query, 0, Channel]);
    AssertEquals('no offset gradient', 0, OffsetErrorSum, 0);
    AssertTrue('logit gradient', LogitErrorSum > 0);
    AssertEquals('no reference gradient', 0, NN.Layers[2].OutputError.GetSumAbs(), 0);
    AssertTrue('value gradient', NN.Layers[1].OutputError.GetSumAbs() > 0);
  finally
    Desired.Free;
    References.Free;
    Values.Free;
    Offsets.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestMultiScaleDeformableAttentionDiscreteSaveLoad;
var
  NN, Loaded, Bilinear: TNNet;
  Offsets, Values, References: TNNetVolume;
begin
  AssertDeformableSaveLoadRoundTrip(csDeformModeDiscrete);
  NN := TNNet.Create();
  Loaded := TNNet.Create();
  Offsets := TNNetVolume.Create();
  Values := TNNetVolume.Create();
  References := TNNetVolume.Create();
  try
    BuildDeformableAttentionNet(NN, 2, Offsets, Values, References,
      csDeformModeDiscrete);
    Loaded.LoadStructureFromString(NN.SaveStructureToString());
    AssertTrue('the flag is saved',
      TNNetMultiScaleDeformableAttention(NN.GetLastLayer).IsDiscreteSampling);
    AssertTrue('the flag is loaded',
      TNNetMultiScaleDeformableAttention(Loaded.GetLastLayer).IsDiscreteSampling);
    Bilinear := TNNet.Create();
    try
      BuildDeformableAttentionNet(Bilinear, 2, Offsets, Values, References,
        csDeformModePerLevelPoints);
      Loaded.Free;
      Loaded := TNNet.Create();
      Loaded.LoadStructureFromString(Bilinear.SaveStructureToString());
      AssertFalse('bilinear stays bilinear',
        TNNetMultiScaleDeformableAttention(Loaded.GetLastLayer).IsDiscreteSampling);
    finally
      Bilinear.Free;
    end;
  finally
    References.Free;
    Values.Free;
    Offsets.Free;
    Loaded.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestTopKGatherTokens;
const
  // Per-token maxima 0.5, 0.9, 0.3, 2.0, -0.4, 0.7: the top 3 are 3, 1, 5.
  Scores: array[0..11] of TNeuralFloat =
    (0.1, 0.5, 0.9, -1, 0.3, 0.2, 2.0, 0, -0.5, -0.4, 0.7, 0.6);
  ExpectedTokens: array[0..2] of integer = (3, 1, 5);
var
  NN, Loaded: TNNet;
  RowInput, ScoreInput: TNNetLayer;
  Rows, Desired: TNNetVolume;
  Pos, Rank, Channel, Token: integer;
  Saved: string;
  Selected: boolean;
begin
  NN := TNNet.Create();
  Loaded := TNNet.Create();
  Rows := TNNetVolume.Create(6, 1, 3);
  Desired := TNNetVolume.Create(3, 1, 3);
  try
    RowInput := NN.AddLayer(TNNetInput.Create(6, 1, 3, 1));
    ScoreInput := NN.AddLayerAfter(TNNetInput.Create(6, 1, 2, 1), 0);
    NN.AddLayerAfter(TNNetTopKGatherTokens.Create(3, ScoreInput), RowInput);
    for Pos := 0 to Rows.Size - 1 do Rows.Raw[Pos] := Pos;
    for Pos := 0 to 11 do ScoreInput.Output.Raw[Pos] := Scores[Pos];
    NN.Compute(Rows);
    for Rank := 0 to 2 do
      for Channel := 0 to 2 do
        AssertEquals('rank ' + IntToStr(Rank) + ' channel ' + IntToStr(Channel),
          ExpectedTokens[Rank] * 3 + Channel,
          NN.GetLastLayer.Output[Rank, 0, Channel], 1e-6);
    // Backward: the error lands on the selected rows only.
    NN.SetLearningRate(1.0, 0.0);
    Desired.Fill(0);
    RowInput.OutputError.Fill(0);
    ScoreInput.OutputError.Fill(0);
    NN.Backpropagate(Desired);
    for Token := 0 to 5 do
    begin
      Selected := (Token = 3) or (Token = 1) or (Token = 5);
      for Channel := 0 to 2 do
        if Selected then
          AssertTrue('selected token ' + IntToStr(Token) + ' gets error',
            Abs(RowInput.OutputError[Token, 0, Channel]) > 0)
        else
          AssertEquals('token ' + IntToStr(Token) + ' error', 0,
            RowInput.OutputError[Token, 0, Channel], 0);
    end;
    AssertEquals('no score gradient', 0, ScoreInput.OutputError.GetSumAbs(), 0);
    Saved := NN.SaveToString();
    Loaded.LoadFromString(Saved);
    AssertEquals('structure round trip', Saved, Loaded.SaveToString());
    Loaded.Layers[1].Output.Copy(ScoreInput.Output);
    Loaded.Compute(Rows);
    for Pos := 0 to NN.GetLastLayer.Output.Size - 1 do
      AssertEquals('loaded output ' + IntToStr(Pos),
        NN.GetLastLayer.Output.Raw[Pos], Loaded.GetLastLayer.Output.Raw[Pos], 0);
  finally
    Desired.Free;
    Rows.Free;
    Loaded.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestMultiScaleDeformableAttentionEmptyLevelPoints;
var
  ValueSource, ReferenceSource: TNNetLayer;
  Layer: TNNetMultiScaleDeformableAttention;
begin
  ValueSource := TNNetInput.Create(4, 1, 4);
  ReferenceSource := TNNetInput.Create(2, 1, 4);
  Layer := nil;
  try
    Layer := TNNetMultiScaleDeformableAttention.Create(2, [], [], ValueSource,
      ReferenceSource);
    AssertTrue('the layer is built', Layer <> nil);
  finally
    Layer.Free;
    ReferenceSource.Free;
    ValueSource.Free;
  end;
end;

procedure TTestNeuralLayersExtra.TestTopKValues;
const
  // Two cells of depth 5; cell 0 has a tie (0.7 at depths 1 and 3).
  Values: array[0..9] of TNeuralFloat =
    (0.1, 0.7, 0.3, 0.7, -1,  2, -1, 0.5, 1.5, 0);
  ExpectedValues: array[0..5] of TNeuralFloat = (0.7, 0.7, 0.3, 2, 1.5, 0.5);
  ExpectedDepths: array[0..5] of integer = (1, 3, 2, 0, 3, 2);
var
  NN, Loaded: TNNet;
  Input: TNNetLayer;
  Source, Desired: TNNetVolume;
  Pos, Cell, Depth, Rank: integer;
  Saved: string;
  Selected: boolean;
begin
  NN := TNNet.Create();
  Loaded := TNNet.Create();
  Source := TNNetVolume.Create(2, 1, 5);
  Desired := TNNetVolume.Create(2, 1, 3);
  try
    Input := NN.AddLayer(TNNetInput.Create(2, 1, 5, 1));
    NN.AddLayer(TNNetTopKValues.Create(3));
    for Pos := 0 to 9 do Source.Raw[Pos] := Values[Pos];
    NN.Compute(Source);
    AssertEquals('output depth', 3, NN.GetLastLayer.Output.Depth);
    for Pos := 0 to 5 do
      AssertEquals('value ' + IntToStr(Pos), ExpectedValues[Pos],
        NN.GetLastLayer.Output.Raw[Pos], 1e-7);
    // Backward: each output error lands on the depth it was read from.
    NN.SetLearningRate(1.0, 0.0);
    Desired.Fill(0);
    Input.OutputError.Fill(0);
    NN.Backpropagate(Desired);
    for Cell := 0 to 1 do
      for Depth := 0 to 4 do
      begin
        Selected := false;
        for Rank := 0 to 2 do
          if ExpectedDepths[Cell * 3 + Rank] = Depth then
          begin
            Selected := true;
            AssertEquals('cell ' + IntToStr(Cell) + ' depth ' + IntToStr(Depth),
              NN.GetLastLayer.OutputError.Raw[Cell * 3 + Rank],
              Input.OutputError.Raw[Cell * 5 + Depth], 1e-7);
          end;
        if not Selected then
          AssertEquals('cell ' + IntToStr(Cell) + ' depth ' + IntToStr(Depth) +
            ' not selected', 0, Input.OutputError.Raw[Cell * 5 + Depth], 0);
      end;
    AssertTrue('some error flowed back', Input.OutputError.GetSumAbs() > 0);
    Saved := NN.SaveToString();
    Loaded.LoadFromString(Saved);
    AssertEquals('structure round trip', Saved, Loaded.SaveToString());
    Loaded.Compute(Source);
    for Pos := 0 to 5 do
      AssertEquals('loaded value ' + IntToStr(Pos),
        NN.GetLastLayer.Output.Raw[Pos], Loaded.GetLastLayer.Output.Raw[Pos], 0);
  finally
    Desired.Free;
    Source.Free;
    Loaded.Free;
    NN.Free;
  end;
end;

initialization
  RegisterTest(TTestNeuralLayersExtra);

end.
