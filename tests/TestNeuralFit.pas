unit TestNeuralFit;

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, Math, fpcunit, testregistry, neuralnetwork, neuralvolume,
  neuralfit, neuralscheduler, neuralthread, neuraldatasets;

type
  // A scheduler whose NextLR always returns the same fixed value, regardless
  // of Epoch/Step. Used to prove the scheduler hook composes as a clean
  // override: assigning a constant scheduler equal to the fixed LR must
  // reproduce the no-scheduler run exactly.
  TConstantLR = class(TNeuralLRScheduler)
  private
    FLR: TNeuralFloat;
  public
    constructor Create(pLR: TNeuralFloat);
    function NextLR(Epoch, Step: integer): TNeuralFloat; override;
  end;

  // Captures the in-loop NaNGuard ErrorProc callback. TNeuralFit.ErrorProc is a
  // TGetStrProc (of object), so we hand it this object's HandleError method and
  // assert the flag flips when the guard fires (and stays clear when it doesn't).
  TNaNGuardProbe = class
  public
    Fired: boolean;
    LastMsg: string;
    constructor Create;
    procedure HandleError(const S: string);
  end;

  // Deterministic, counter-addressed training-data source for the gradient
  // accumulation equivalence test. It owns a fixed pool of (input,target)
  // samples and, given the within-micro-batch index and the owning Fit's
  // CurrentAccumulationStep, returns the GLOBAL sample of an effective batch.
  // This makes "N micro-batches of M" draw the SAME M*N samples in the SAME
  // order as "one true batch of M*N", which is what the equivalence proof needs.
  TAccumDataSource = class
  public
    FFit: TNeuralFitBase;
    FMicroBatch: integer;          // M, the per-micro-batch size
    FPoolIn, FPoolOut: array of TNNetVolume;
    constructor Create(pMicroBatch, pPoolSize, pInDepth, pOutDepth: integer);
    destructor Destroy; override;
    procedure GetPair(Idx, ThreadId: integer; vInput, vOutput: TNNetVolume);
  end;

  // OnAfterStep probe for the EMA tests. Fires inside the epoch loop right
  // after each optimizer step (and thus after the per-step EMA update), BEFORE
  // the end-of-Fit FAvgWeight overwrite of the live net. On every step it
  // snapshots the LIVE last-layer weights and the EMA SHADOW last-layer weights,
  // so after Fit the snapshots hold the final-step values that must satisfy the
  // EMA invariants (which the post-Fit FNN, overwritten by FAvgWeight, does not).
  TEMAStepProbe = class
  public
    FFit: TNeuralFitBase;
    Live, Shadow: TNNetVolume;   // last-step snapshots (owned)
    HadShadow: boolean;
    constructor Create(pFit: TNeuralFitBase);
    destructor Destroy; override;
    procedure AfterStep(Sender: TObject);
  end;

  // OutputErrorFn probe: multiplies the default training error by Factor.
  TOutputErrorScaler = class
  public
    Factor: TNeuralFloat;
    CallCount: integer;
    procedure ScaleError(pInput, pExpectedOutput, pFoundOutput,
      pOutputError: TNNetVolume; ThreadId: integer);
  end;

  // Requests an early stop once the fit has run StopStep optimizer steps.
  TStopAtStepCallback = class(TNeuralFitCallback)
  public
    StopStep: integer;
    procedure OnStepEnd(Sender: TNeuralFitBase; GlobalStep: integer); override;
  end;

  // Records the checkpoint written by epoch 1, makes later validations miss so
  // no new record is saved, and requests a stop inside epoch 3.
  TQuitAfterBestCallback = class(TNeuralFitCallback)
  public
    FileName, BestFile: string;
    BestWeights: TNNetVolume;
    procedure OnEpochEnd(Sender: TNeuralFitBase; Epoch: integer); override;
    procedure OnStepEnd(Sender: TNeuralFitBase; GlobalStep: integer); override;
  end;

  // Reach the protected thread count, hit counters and training loader.
  TNeuralFitWithAccess = class(TNeuralFit);
  TImageLoadingFitWithAccess = class(TNeuralImageLoadingFit);
  TImageFitWithAccess = class(TNeuralImageFit);

  EWorkerFailure = class(Exception);

  // Pairs of one value, the picture index, for the worker tests: the worker of
  // thread FailingThread raises (in training or in the held-out pass).
  TWorkerDataSource = class
  public
    FailingThread: integer;
    IsFailingInHeldOut: boolean;
    HeldOutCalls: array of LongInt;
    procedure GetTrainingPair(Idx, ThreadId: integer; vInput, vOutput: TNNetVolume);
    procedure GetHeldOutPair(Idx, ThreadId: integer; vInput, vOutput: TNNetVolume);
  end;

  // Runs FitLoading so the test thread can bound its wait; keeps the error.
  TFitLoadingRunner = class(TThread)
  public
    Fit: TNeuralFit;
    Net: TNNet;
    Source: TWorkerDataSource;
    ErrorClass: TClass;
    ErrorMessage: string;
    procedure Execute; override;
  end;

  TTestNeuralFit = class(TTestCase)
  private
    function RunAccumFit(MicroBatch, AccumSteps, Epochs: integer;
      out FinalLoss: TNeuralFloat): TNNetVolume;
  published
    // Optimizer tests
    procedure TestSGDOptimizerCreation;
    procedure TestAdamOptimizerCreation;
    procedure TestAdamOptimizerReset;
    
    // TNeuralFitBase property tests
    procedure TestFitBaseDefaultProperties;
    procedure TestFitBaseLearningRateProperties;
    procedure TestFitBaseClipProperties;
    procedure TestClipDeltaKeepsClipValue;
    
    // TNeuralImageFit tests
    procedure TestImageFitCreation;
    procedure TestImageFitDataAugmentationProperties;
    
    // TNeuralFit tests
    procedure TestNeuralFitCreation;
    procedure TestNeuralFitHideMessages;
    
    // Regression comparison function tests
    procedure TestRegressionCompare;
    procedure TestRegressionCompareWide;
    procedure TestEnableRegressionComparison;

    // NaN/Inf guard tests
    procedure TestNaNGuardDefaultOff;
    procedure TestFirstLayerWithNonFiniteAllFinite;
    procedure TestFirstLayerWithNonFiniteDetectsLayer;
    procedure TestFirstLayerWithNonFiniteDetectsInf;
    // End-to-end: NaNGuard aborts a live Fit on a rigged net, and stays silent
    // on the same net/data when it is well-behaved.
    procedure TestNaNGuardAbortsTrainingOnInf;
    procedure TestNaNGuardSilentOnHealthyNet;

    // Scheduler wiring
    procedure TestSchedulerDefaultsNil;
    procedure TestConstantSchedulerMatchesFixedLR;
    procedure TestMultiThreadedFitReducesLoss;
    procedure TestPlateauKeepsLRWhileValidationImproves;
    procedure TestPlateauKeepsLRWithoutValidation;

    // AdamW optimizer (decoupled weight decay) tests
    procedure TestAdamWOptimizerCreation;
    procedure TestDecoupledWeightDecayExactMath;
    procedure TestAdamWZeroDecayMatchesAdam;
    procedure TestAdamWShrinksWeightsVsAdam;
    procedure TestAdamWTrainingLearns;

    // Label smoothing tests
    procedure TestLabelSmoothingDefaultZero;
    procedure TestLabelSmoothingTargetMath;
    procedure TestLabelSmoothingZeroIsBitIdentical;

    // Gradient accumulation tests
    procedure TestAccumulationStepsDefaultsToOne;
    procedure TestAccumulationStepsClampsBelowOne;
    procedure TestAccumulationEqualsBigBatch;
    procedure TestImageFitAccumulationEqualsBigBatch;
    procedure TestChannelShiftRateBoundsMultiplier;

    // EMA shadow-weights tests
    procedure TestEMADefaultsOff;
    procedure TestEMADecayZeroEqualsLive;
    procedure TestEMAConvexBlend;
    procedure TestEMAApplyRestoreRoundTrip;
    procedure TestEMADisabledIsBitIdentical;

    // Parameter groups (PyTorch param_groups port)
    procedure TestParamGroupDefaultsOff;
    procedure TestL2DecayExcludeBiasKeepsBias;
    procedure TestL2DecayDefaultDecaysBias;
    procedure TestNormLayerLearningRateMultiplier;

    // Batch-level mixup / CutMix augmentation
    procedure TestBatchAugDefaultsOff;
    procedure TestMixedSoftTargetSumsToOne;
    procedure TestMixedSoftTargetLambdaOneIsOneHot;
    procedure TestMixedSoftTargetSameTag;
    procedure TestMixupImageFitConverges;
    procedure TestCutMixImageFitConverges;

    // Custom output-error hook (OutputErrorFn)
    procedure TestOutputErrorFnDrivesTheStep;
    procedure TestStopKeepsBestCheckpoint;

    // Fit faults L1 and L2 (tasklist.md)
    procedure TestClassifyImageIgnoresThePreviousAnswer;
    procedure TestLoadingFitDrawsOnlyItsOwnRange;
    procedure TestImageLoadingFitDimensions;
    procedure TestImageLoadingFitWorkerFailure;
    procedure TestFailingWorkerEndsTheFit;
    procedure TestHeldOutPassCountsEveryPicture;
    procedure TestImageFitHeldOutPassCountsEveryPicture;

    // TNNetActNorm on a net that runs no forward before Fit
    procedure TestFitKeepsActNormWeights;
    procedure TestImageFitKeepsActNormWeights;
    procedure TestFitKeepsActNormDataDependentInit;
    procedure TestFitUsesActNormLogDetLossWeight;
  end;

implementation

procedure TOutputErrorScaler.ScaleError(pInput, pExpectedOutput, pFoundOutput,
  pOutputError: TNNetVolume; ThreadId: integer);
begin
  pOutputError.Mul(Factor);
  Inc(CallCount);
end;

constructor TNaNGuardProbe.Create;
begin
  inherited Create;
  Fired := False;
  LastMsg := '';
end;

procedure TNaNGuardProbe.HandleError(const S: string);
begin
  Fired := True;
  LastMsg := S;
end;

constructor TConstantLR.Create(pLR: TNeuralFloat);
begin
  inherited Create();
  FLR := pLR;
end;

function TConstantLR.NextLR(Epoch, Step: integer): TNeuralFloat;
begin
  Result := FLR;
end;

procedure TTestNeuralFit.TestSGDOptimizerCreation;
var
  Optimizer: TNeuralOptimizerSGD;
begin
  Optimizer := TNeuralOptimizerSGD.Create;
  try
    AssertTrue('SGD optimizer should be created', Optimizer <> nil);
  finally
    Optimizer.Free;
  end;
end;

procedure TTestNeuralFit.TestAdamOptimizerCreation;
var
  Optimizer: TNeuralOptimizerAdam;
begin
  Optimizer := TNeuralOptimizerAdam.Create;
  try
    AssertTrue('Adam optimizer should be created', Optimizer <> nil);
  finally
    Optimizer.Free;
  end;
end;

procedure TTestNeuralFit.TestAdamOptimizerReset;
var
  Optimizer: TNeuralOptimizerAdam;
begin
  // Test creating with custom parameters
  Optimizer := TNeuralOptimizerAdam.Create(0.9, 0.999, 1e-08);
  try
    AssertTrue('Adam optimizer with custom params should be created', Optimizer <> nil);
    // Note: Reset requires NN to be set, so we just test creation
    AssertTrue('Optimizer should be valid', True);
  finally
    Optimizer.Free;
  end;
end;

procedure TTestNeuralFit.TestFitBaseDefaultProperties;
var
  Fit: TNeuralFit;
begin
  Fit := TNeuralFit.Create;
  try
    // Test default property values
    AssertTrue('Default learning rate should be positive', Fit.InitialLearningRate > 0);
    AssertTrue('Default inertia should be non-negative', Fit.Inertia >= 0);
    AssertTrue('Not running by default', not Fit.Running);
    AssertEquals('Initial epoch should be 0', 0, Fit.CurrentEpoch);
  finally
    Fit.Free;
  end;
end;

procedure TTestNeuralFit.TestFitBaseLearningRateProperties;
var
  Fit: TNeuralFit;
begin
  Fit := TNeuralFit.Create;
  try
    // Test setting properties
    Fit.InitialLearningRate := 0.01;
    AssertEquals('Learning rate should be 0.01', 0.01, Fit.InitialLearningRate, 0.0001);
    
    Fit.LearningRateDecay := 0.1;
    AssertEquals('Learning rate decay should be 0.1', 0.1, Fit.LearningRateDecay, 0.0001);
    
    Fit.Inertia := 0.9;
    AssertEquals('Inertia should be 0.9', 0.9, Fit.Inertia, 0.0001);
    
    Fit.CyclicalLearningRateLen := 10;
    AssertEquals('Cyclical LR len should be 10', 10, Fit.CyclicalLearningRateLen);
  finally
    Fit.Free;
  end;
end;

procedure TTestNeuralFit.TestFitBaseClipProperties;
var
  Fit: TNeuralFit;
begin
  Fit := TNeuralFit.Create;
  try
    // Test clip properties
    AssertEquals('ClipValue should default to 0.0 (disabled)', 0.0, Fit.ClipValue, 0.0);
    Fit.ClipDelta := 1.0;
    AssertEquals('ClipDelta should be 1.0', 1.0, Fit.ClipDelta, 0.0001);
    Fit.ClipValue := 0.5;
    AssertEquals('ClipValue should be 0.5', 0.5, Fit.ClipValue, 0.0001);

    Fit.L2Decay := 0.0001;
    AssertEquals('L2Decay should be 0.0001', 0.0001, Fit.L2Decay, 0.00001);
  finally
    Fit.Free;
  end;
end;

procedure TTestNeuralFit.TestClipDeltaKeepsClipValue;
var
  Fit: TNeuralFit;
begin
  Fit := TNeuralFit.Create;
  try
    Fit.ClipValue := 0.5;
    Fit.ClipDelta := 1.0;
    AssertEquals('ClipDelta must not reset ClipValue', 0.5, Fit.ClipValue, 0.0001);
    AssertEquals('ClipDelta must zero ClipNorm', 0.0, Fit.ClipNorm, 0.0);
    Fit.ClipNorm := 1.0;
    AssertEquals('ClipNorm must not reset ClipValue', 0.5, Fit.ClipValue, 0.0001);
    AssertEquals('ClipNorm must zero ClipDelta', 0.0, Fit.ClipDelta, 0.0);
  finally
    Fit.Free;
  end;
end;

procedure TTestNeuralFit.TestImageFitCreation;
var
  Fit: TNeuralImageFit;
begin
  Fit := TNeuralImageFit.Create;
  try
    AssertTrue('Image fit should be created', Fit <> nil);
    // Test default data augmentation properties
    AssertTrue('HasFlipX should be available', True);
  finally
    Fit.Free;
  end;
end;

procedure TTestNeuralFit.TestImageFitDataAugmentationProperties;
var
  Fit: TNeuralImageFit;
begin
  Fit := TNeuralImageFit.Create;
  try
    // Test data augmentation properties
    Fit.HasFlipX := True;
    AssertTrue('HasFlipX should be True', Fit.HasFlipX);
    
    Fit.HasFlipX := False;
    AssertFalse('HasFlipX should be False', Fit.HasFlipX);
    
    Fit.HasFlipY := True;
    AssertTrue('HasFlipY should be True', Fit.HasFlipY);
    
    Fit.HasMakeGray := True;
    AssertTrue('HasMakeGray should be True', Fit.HasMakeGray);
    
    Fit.HasImgCrop := True;
    AssertTrue('HasImgCrop should be True', Fit.HasImgCrop);
    
    Fit.MaxCropSize := 4;
    AssertEquals('MaxCropSize should be 4', 4, Fit.MaxCropSize);
  finally
    Fit.Free;
  end;
end;

procedure TTestNeuralFit.TestNeuralFitCreation;
var
  Fit: TNeuralFit;
begin
  Fit := TNeuralFit.Create;
  try
    AssertTrue('Neural fit should be created', Fit <> nil);
  finally
    Fit.Free;
  end;
end;

procedure TTestNeuralFit.TestNeuralFitHideMessages;
var
  Fit: TNeuralFit;
begin
  Fit := TNeuralFit.Create;
  try
    // Test hiding messages (should not crash)
    Fit.HideMessages;
    Fit.Verbose := False;
    AssertFalse('Verbose should be False', Fit.Verbose);
  finally
    Fit.Free;
  end;
end;

procedure TTestNeuralFit.TestRegressionCompare;
var
  A, B: TNNetVolume;
begin
  A := TNNetVolume.Create(3, 1, 1);
  B := TNNetVolume.Create(3, 1, 1);
  try
    // Test exact match
    A.FData[0] := 0.5;
    A.FData[1] := 0.7;
    A.FData[2] := 0.3;
    B.FData[0] := 0.5;
    B.FData[1] := 0.7;
    B.FData[2] := 0.3;
    AssertTrue('Exact match should return True', RegressionCompare(A, B, 0));
    
    // Test within tolerance (0.09 difference, threshold is 0.1)
    B.FData[0] := 0.59;
    B.FData[1] := 0.61;
    B.FData[2] := 0.21;
    AssertTrue('Within tolerance should return True', RegressionCompare(A, B, 0));
    
    // Test outside tolerance (0.15 difference, threshold is 0.1)
    B.FData[0] := 0.65;
    AssertFalse('Outside tolerance should return False', RegressionCompare(A, B, 0));
    
    // Test size mismatch
    B.Resize(2, 1, 1);
    AssertFalse('Size mismatch should return False', RegressionCompare(A, B, 0));
  finally
    A.Free;
    B.Free;
  end;
end;

procedure TTestNeuralFit.TestRegressionCompareWide;
var
  A, B: TNNetVolume;
begin
  A := TNNetVolume.Create(3, 1, 1);
  B := TNNetVolume.Create(3, 1, 1);
  try
    // Test exact match
    A.FData[0] := 10.0;
    A.FData[1] := 20.0;
    A.FData[2] := 30.0;
    B.FData[0] := 10.0;
    B.FData[1] := 20.0;
    B.FData[2] := 30.0;
    AssertTrue('Exact match should return True', RegressionCompareWide(A, B, 0));
    
    // Test within tolerance (0.9 difference, threshold is 1.0)
    B.FData[0] := 10.9;
    B.FData[1] := 19.1;
    B.FData[2] := 29.5;
    AssertTrue('Within tolerance should return True', RegressionCompareWide(A, B, 0));
    
    // Test outside tolerance (1.5 difference, threshold is 1.0)
    B.FData[0] := 11.5;
    AssertFalse('Outside tolerance should return False', RegressionCompareWide(A, B, 0));
  finally
    A.Free;
    B.Free;
  end;
end;

procedure TTestNeuralFit.TestEnableRegressionComparison;
var
  Fit: TNeuralFit;
begin
  Fit := TNeuralFit.Create;
  try
    // Test enabling regression comparison (should not crash)
    Fit.EnableRegressionComparison();
    AssertTrue('InferHitFn should be assigned', Fit.InferHitFn <> nil);
    
    Fit.EnableRegressionComparisonWide();
    AssertTrue('InferHitFn should be assigned for wide comparison', Fit.InferHitFn <> nil);
  finally
    Fit.Free;
  end;
end;

procedure TTestNeuralFit.TestNaNGuardDefaultOff;
var
  Fit: TNeuralFit;
begin
  Fit := TNeuralFit.Create;
  try
    // The guard must be OFF by default so the default training path is unchanged.
    AssertFalse('NaNGuard should be False by default', Fit.NaNGuard);
    Fit.NaNGuard := True;
    AssertTrue('NaNGuard should be settable to True', Fit.NaNGuard);
  finally
    Fit.Free;
  end;
end;

procedure TTestNeuralFit.TestFirstLayerWithNonFiniteAllFinite;
var
  NN: TNNet;
  Input: TNNetVolume;
begin
  RandSeed := 424242;
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(4, 1, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(3));
    NN.AddLayer(TNNetFullConnectLinear.Create(2));
    Input.Fill(1.0);
    NN.Compute(Input);
    // On an all-finite net the helper must return -1.
    AssertEquals('All-finite net should return -1', -1,
      NN.FirstLayerWithNonFinite());
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralFit.TestFirstLayerWithNonFiniteDetectsLayer;
var
  NN: TNNet;
  Input: TNNetVolume;
  TargetIdx: integer;
begin
  RandSeed := 424242;
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(4, 1, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(3));
    NN.AddLayer(TNNetFullConnectLinear.Create(2));
    Input.Fill(1.0);
    NN.Compute(Input);
    AssertEquals('Net should be finite before poking NaN', -1,
      NN.FirstLayerWithNonFinite());

    // Deliberately seed a NaN into a chosen layer's Output volume.
    TargetIdx := 1;
    NN.Layers[TargetIdx].Output.FData[0] := NaN;
    AssertEquals('Helper should detect the poked NaN layer', TargetIdx,
      NN.FirstLayerWithNonFinite());
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralFit.TestFirstLayerWithNonFiniteDetectsInf;
var
  NN: TNNet;
  Input: TNNetVolume;
  TargetIdx: integer;
begin
  RandSeed := 424242;
  NN := TNNet.Create();
  Input := TNNetVolume.Create(4, 1, 1);
  try
    NN.AddLayer(TNNetInput.Create(4, 1, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(3));
    NN.AddLayer(TNNetFullConnectLinear.Create(2));
    Input.Fill(1.0);
    NN.Compute(Input);

    // Seed a +Inf into the last layer's Output and confirm it is detected.
    TargetIdx := NN.GetLastLayerIdx();
    NN.Layers[TargetIdx].Output.FData[0] := Infinity;
    AssertEquals('Helper should detect the poked Inf layer', TargetIdx,
      NN.FirstLayerWithNonFinite());
  finally
    NN.Free;
    Input.Free;
  end;
end;

procedure TTestNeuralFit.TestSchedulerDefaultsNil;
var
  Fit: TNeuralFit;
begin
  Fit := TNeuralFit.Create;
  try
    // The scheduler must be OPTIONAL and unset by default so the legacy
    // fixed/decay/cyclical LR path stays byte-for-byte unchanged.
    AssertTrue('Scheduler should default to nil', Fit.Scheduler = nil);
  finally
    Fit.Free;
  end;
end;

// Builds a fresh tiny regression net under a fixed seed so two builds are
// bit-identical at initialization.
function BuildFitNet: TNNet;
begin
  RandSeed := 424242;
  Result := TNNet.Create();
  Result.AddLayer([
    TNNetInput.Create(2),
    TNNetFullConnectReLU.Create(8),
    TNNetFullConnectLinear.Create(1)
  ]);
  Result.SetLearningRate(0.01, 0.9);
end;

// Builds the tiny XOR-ish training set used by the scheduler regression test.
function BuildFitPairs: TNNetVolumePairList;
var
  I: integer;
  Pair: TNNetVolumePair;
begin
  Result := TNNetVolumePairList.Create();
  for I := 0 to 3 do
  begin
    Pair := TNNetVolumePair.Create();
    Pair.A.ReSize(2, 1, 1);
    Pair.B.ReSize(1, 1, 1);
    Pair.A.Raw[0] := (I and 1);
    Pair.A.Raw[1] := ((I shr 1) and 1);
    Pair.B.Raw[0] := (I and 1) xor ((I shr 1) and 1);
    Result.Add(Pair);
  end;
end;

// Trains Net with an OPTIONAL scheduler and returns the last-layer weight
// vector after training (no best-model reload, so weights are the live ones).
procedure RunFit(Net: TNNet; Sched: TNeuralLRScheduler; out W: TNNetVolume);
var
  Fit: TNeuralFit;
  Pairs: TNNetVolumePairList;
begin
  Pairs := BuildFitPairs();
  // Reseed immediately before Fit so both runs see the same RNG stream
  // (Fit shuffles batches off the global RNG); the only difference between
  // the baseline and scheduler runs is then the scheduler hook itself.
  RandSeed := 100;
  Fit := TNeuralFit.Create;
  try
    Fit.HideMessages;
    Fit.Verbose := False;
    // Single thread so the only difference between the two runs is the
    // scheduler hook (thread-reduction order is otherwise nondeterministic).
    Fit.MaxThreadNum := 1;
    // Hold the built-in LR constant (decay 0) so the no-scheduler path keeps
    // a fixed LR equal to the constant scheduler's value.
    Fit.InitialLearningRate := 0.01;
    Fit.LearningRateDecay := 0;
    Fit.StaircaseEpochs := 1;
    Fit.LoadBestAtEnd := False; // keep live trained weights, avoid reload
    Fit.Scheduler := Sched;     // nil for the baseline run
    Fit.Fit(Net, Pairs, nil, nil, 4, 20);
    W := TNNetVolume.Create();
    W.Copy(Net.GetLastLayer.Neurons[0].Weights);
  finally
    Fit.Free;
    Pairs.Free;
  end;
end;

// Trains a linear regression for 6 epochs under TReduceLROnPlateau (patience 2,
// cooldown 0) and returns the final learning rate. Validation uses the training set.
function RunPlateauFit(UseValidation: boolean): TNeuralFloat;
var
  Net: TNNet;
  Fit: TNeuralFit;
  Pairs: TNNetVolumePairList;
  Pair: TNNetVolumePair;
  Sched: TReduceLROnPlateau;
  ValidationPairs: TNNetVolumePairList;
  I: integer;
  X0, X1: TNeuralFloat;
begin
  RandSeed := 7;
  Pairs := TNNetVolumePairList.Create();
  for I := 0 to 255 do
  begin
    X0 := Random;
    X1 := Random;
    Pair := TNNetVolumePair.Create();
    Pair.A.ReSize(2, 1, 1);
    Pair.B.ReSize(1, 1, 1);
    Pair.A.Raw[0] := X0;
    Pair.A.Raw[1] := X1;
    Pair.B.Raw[0] := 0.5 * X0 - 0.3 * X1 + 0.1;
    Pairs.Add(Pair);
  end;
  if UseValidation then ValidationPairs := Pairs else ValidationPairs := nil;
  Net := TNNet.Create();
  Sched := TReduceLROnPlateau.Create(0.001, pmMin, 0.5, 2, 1e-4, ptRel, 0, 0);
  Fit := TNeuralFit.Create;
  try
    Net.AddLayer([
      TNNetInput.Create(2),
      TNNetFullConnectReLU.Create(16),
      TNNetFullConnectLinear.Create(1)
    ]);
    Fit.HideMessages;
    Fit.Verbose := False;
    Fit.MaxThreadNum := 1;
    Fit.InitialLearningRate := 0.001;
    Fit.LearningRateDecay := 0;
    Fit.StaircaseEpochs := 1;
    Fit.LoadBestAtEnd := False;
    Fit.EnableMonopolarHitComparison();
    Fit.Scheduler := Sched;
    Fit.Fit(Net, Pairs, ValidationPairs, nil, 16, 6);
    Result := Fit.CurrentLearningRate;
  finally
    Fit.Free;
    Sched.Free;
    Net.Free;
    Pairs.Free;
  end;
end;

procedure TTestNeuralFit.TestPlateauKeepsLRWhileValidationImproves;
begin
  AssertEquals('Plateau scheduler must keep the LR while validation improves',
    0.001, RunPlateauFit(True), 1e-7);
end;

procedure TTestNeuralFit.TestPlateauKeepsLRWithoutValidation;
begin
  AssertEquals('Plateau scheduler must keep the LR when no metric is reported',
    0.001, RunPlateauFit(False), 1e-7);
end;

// Exercises the cross-thread delta reduction in RunNNThread: workers publish
// "my subtree is merged" through FFinishedThread and spin on their partner's
// slot. A lost publication hangs the run; a delta read that races ahead of the
// partner's writes shows up as a network that does not learn. Four threads
// cover both wait sites (thread 0 waits on 1 and on 2, thread 2 waits on 3)
// without oversubscribing a 4-core box - the waits are busy-spins, so more
// threads than cores makes the test minutes long instead of milliseconds.
procedure TTestNeuralFit.TestMultiThreadedFitReducesLoss;
var
  Net: TNNet;
  Fit: TNeuralFit;
  Pairs: TNNetVolumePairList;
  Pair: TNNetVolumePair;
  I, RunIdx: integer;
  X0, X1: TNeuralFloat;
  Predicted: TNNetVolume;
begin
  for RunIdx := 1 to 2 do
  begin
    RandSeed := 909 + RunIdx;
    Pairs := TNNetVolumePairList.Create();
    for I := 0 to 63 do
    begin
      X0 := Random;
      X1 := Random;
      Pair := TNNetVolumePair.Create();
      Pair.A.ReSize(2, 1, 1);
      Pair.B.ReSize(1, 1, 1);
      Pair.A.Raw[0] := X0;
      Pair.A.Raw[1] := X1;
      Pair.B.Raw[0] := 0.5 * X0 - 0.3 * X1 + 0.1;
      Pairs.Add(Pair);
    end;
    Net := TNNet.Create();
    Predicted := TNNetVolume.Create(1, 1, 1);
    Fit := TNeuralFit.Create;
    try
      Net.AddLayer([
        TNNetInput.Create(2),
        TNNetFullConnectReLU.Create(16),
        TNNetFullConnectLinear.Create(1)
      ]);
      Net.SetLearningRate(0.05, 0.9);
      Fit.HideMessages;
      Fit.Verbose := False;
      Fit.MaxThreadNum := 4;   // pairwise merge plus one stride-2 merge
      Fit.InitialLearningRate := 0.05;
      Fit.LearningRateDecay := 0;
      Fit.StaircaseEpochs := 1;
      Fit.LoadBestAtEnd := False;
      Fit.Fit(Net, Pairs, nil, nil, 16, 10);
      AssertTrue('Training must have run multi-threaded', Fit.MaxThreadNum > 1);
      // A reduction that dropped a worker's deltas leaves the net untrained.
      Net.Compute(Pairs[0].A);
      Net.GetOutput(Predicted);
      AssertTrue('Prediction must be finite',
        not IsNan(Predicted.Raw[0]) and not IsInfinite(Predicted.Raw[0]));
      AssertTrue('Run ' + IntToStr(RunIdx) + ': multi-threaded training must fit the ' +
        'linear target (got ' + FloatToStr(Predicted.Raw[0]) + ' want ' +
        FloatToStr(Pairs[0].B.Raw[0]) + ')',
        Abs(Predicted.Raw[0] - Pairs[0].B.Raw[0]) < 0.1);
    finally
      Fit.Free;
      Predicted.Free;
      Net.Free;
      Pairs.Free;
    end;
  end;
end;

procedure TTestNeuralFit.TestConstantSchedulerMatchesFixedLR;
var
  NetA, NetB: TNNet;
  WA, WB: TNNetVolume;
  Sched: TConstantLR;
  I: integer;
begin
  WA := nil;
  WB := nil;
  Sched := nil;
  NetA := BuildFitNet();          // baseline: no scheduler, fixed LR 0.01
  NetB := BuildFitNet();          // same seed -> identical init weights
  try
    Sched := TConstantLR.Create(0.01);
    RunFit(NetA, nil, WA);        // legacy fixed-LR path
    RunFit(NetB, Sched, WB);      // scheduler path, same constant LR

    AssertEquals('Weight vector size must match', WA.Size, WB.Size);
    for I := 0 to WA.Size - 1 do
      AssertEquals('Constant-scheduler weights must match fixed-LR weights',
        WA.FData[I], WB.FData[I], 1e-6);
  finally
    WA.Free;
    WB.Free;
    Sched.Free;
    NetA.Free;
    NetB.Free;
  end;
end;

procedure TTestNeuralFit.TestNaNGuardAbortsTrainingOnInf;
var
  Net: TNNet;
  Pairs: TNNetVolumePairList;
  Fit: TNeuralFit;
  Probe: TNaNGuardProbe;
  OldMask: TFPUExceptionMask;
const
  cEpochs = 20;
begin
  Net := BuildFitNet();
  Pairs := BuildFitPairs();
  Fit := TNeuralFit.Create;
  Probe := TNaNGuardProbe.Create;
  // Mask invalid-op/overflow/zero-divide so the planted Inf propagates as a
  // value (the NaNGuard's job is to detect such non-finite values) instead of
  // trapping as a hardware FP exception. Real training loops that rely on the
  // guard run with these masked. Restored in the finally block.
  OldMask := GetExceptionMask;
  SetExceptionMask(OldMask + [exInvalidOp, exOverflow, exZeroDivide,
    exDenormalized, exUnderflow, exPrecision]);
  try
    // Rig the net: plant a +Inf into a hidden-layer weight so the very first
    // forward pass produces a non-finite activation. The guard scans after
    // forward+backward, so it must fire on the first batch of epoch 0.
    Net.Layers[1].Neurons[0].Weights.FData[0] := Infinity;

    Fit.HideMessages;
    Fit.Verbose := False;
    Fit.MaxThreadNum := 1;          // single thread, deterministic
    Fit.InitialLearningRate := 0.01;
    Fit.LearningRateDecay := 0;
    Fit.StaircaseEpochs := 1;
    Fit.LoadBestAtEnd := False;
    Fit.NaNGuard := True;
    // Capture the guard's ErrorProc so we can assert it actually fired.
    Fit.ErrorProc := {$IFDEF FPC}@{$ENDIF}Probe.HandleError;

    Fit.Fit(Net, Pairs, nil, nil, 4, cEpochs);

    // Observable signals the guard documents: it fires FErrorProc and sets
    // FShouldQuit (exposed as ShouldQuit), which breaks the epoch loop early.
    AssertTrue('NaNGuard ErrorProc must fire on a non-finite net', Probe.Fired);
    AssertTrue('NaNGuard message must mention non-finite/NaNGuard',
      Pos('NaNGuard', Probe.LastMsg) > 0);
    AssertTrue('NaNGuard must set ShouldQuit to abort training',
      Fit.ShouldQuit);
    AssertTrue('Training must abort before the full epoch budget',
      Fit.CurrentEpoch < cEpochs);
  finally
    SetExceptionMask(OldMask);
    Fit.Free;
    Probe.Free;
    Pairs.Free;
    Net.Free;
  end;
end;

procedure TTestNeuralFit.TestNaNGuardSilentOnHealthyNet;
var
  Net: TNNet;
  Pairs: TNNetVolumePairList;
  Fit: TNeuralFit;
  Probe: TNaNGuardProbe;
const
  cEpochs = 20;
begin
  // Complement of the abort test: the SAME net/data, NaNGuard ON, but NOT
  // rigged and with a sane LR must train to completion without firing.
  Net := BuildFitNet();
  Pairs := BuildFitPairs();
  Fit := TNeuralFit.Create;
  Probe := TNaNGuardProbe.Create;
  try
    Fit.HideMessages;
    Fit.Verbose := False;
    Fit.MaxThreadNum := 1;
    Fit.InitialLearningRate := 0.01;
    Fit.LearningRateDecay := 0;
    Fit.StaircaseEpochs := 1;
    Fit.LoadBestAtEnd := False;
    Fit.NaNGuard := True;
    Fit.ErrorProc := {$IFDEF FPC}@{$ENDIF}Probe.HandleError;

    Fit.Fit(Net, Pairs, nil, nil, 4, cEpochs);

    AssertFalse('NaNGuard must stay silent on a well-behaved net', Probe.Fired);
    AssertFalse('Healthy training must not set ShouldQuit', Fit.ShouldQuit);
    AssertEquals('Healthy training must run the full epoch budget',
      cEpochs, Fit.CurrentEpoch);
  finally
    Fit.Free;
    Probe.Free;
    Pairs.Free;
    Net.Free;
  end;
end;

// Trains Net with the given OPTIONAL optimizer (nil = default SGD path) and
// returns the last-layer weight vector after training. Mirrors RunFit but
// exercises the Optimizer property instead of the Scheduler property.
procedure RunFitWithOptimizer(Net: TNNet; Opt: TNeuralOptimizer;
  out W: TNNetVolume);
var
  Fit: TNeuralFit;
  Pairs: TNNetVolumePairList;
begin
  Pairs := BuildFitPairs();
  // Reseed immediately before Fit so runs see the same RNG stream; the only
  // difference between two runs is then the optimizer itself.
  RandSeed := 100;
  Fit := TNeuralFit.Create;
  try
    Fit.HideMessages;
    Fit.Verbose := False;
    Fit.MaxThreadNum := 1;
    Fit.InitialLearningRate := 0.01;
    Fit.LearningRateDecay := 0;
    Fit.StaircaseEpochs := 1;
    Fit.LoadBestAtEnd := False;
    if Opt <> nil then Fit.Optimizer := Opt; // caller keeps ownership
    Fit.Fit(Net, Pairs, nil, nil, 4, 20);
    W := TNNetVolume.Create();
    W.Copy(Net.GetLastLayer.Neurons[0].Weights);
  finally
    Fit.Free;
    Pairs.Free;
  end;
end;

// Mean squared error of Net over the tiny XOR-ish set from BuildFitPairs.
function FitNetMSE(Net: TNNet): TNeuralFloat;
var
  Pairs: TNNetVolumePairList;
  Output: TNNetVolume;
  I: integer;
  Diff: TNeuralFloat;
begin
  Result := 0;
  Output := TNNetVolume.Create(1, 1, 1);
  Pairs := BuildFitPairs();
  try
    for I := 0 to Pairs.Count - 1 do
    begin
      Net.Compute(Pairs[I].A);
      Net.GetOutput(Output);
      Diff := Output.FData[0] - Pairs[I].B.FData[0];
      Result := Result + Diff * Diff;
    end;
    Result := Result / Pairs.Count;
  finally
    Pairs.Free;
    Output.Free;
  end;
end;

procedure TTestNeuralFit.TestAdamWOptimizerCreation;
var
  Optimizer: TNeuralOptimizerAdamW;
begin
  Optimizer := TNeuralOptimizerAdamW.Create(0.9, 0.999, 1e-08, 0.01);
  try
    AssertTrue('AdamW optimizer should be created', Optimizer <> nil);
    AssertEquals('WeightDecay should round-trip', 0.01,
      Optimizer.WeightDecay, 1e-9);
    Optimizer.WeightDecay := 0.1;
    AssertEquals('WeightDecay should be writable', 0.1,
      Optimizer.WeightDecay, 1e-6);
  finally
    Optimizer.Free;
  end;
end;

procedure TTestNeuralFit.TestDecoupledWeightDecayExactMath;
var
  NN: TNNet;
  OldFC, OldLN: TNNetVolume;
  OldBias: TNeuralFloat;
  I: integer;
const
  cRate = 0.01; // = LearningRate * WeightDecay in an AdamW step
begin
  // Controlled single decay step: weights of a neuron-bearing trainable
  // layer must scale EXACTLY by (1 - rate); its biases and any
  // normalization layer's parameters must be left untouched.
  RandSeed := 424242;
  NN := TNNet.Create();
  OldFC := TNNetVolume.Create();
  OldLN := TNNetVolume.Create();
  try
    NN.AddLayer(TNNetInput.Create(4, 1, 1));
    NN.AddLayer(TNNetFullConnectReLU.Create(3));
    NN.AddLayer(TNNetLayerNorm.Create());
    NN.AddLayer(TNNetFullConnectLinear.Create(2));

    OldFC.Copy(NN.Layers[1].Neurons[0].Weights);
    OldBias := NN.Layers[1].Neurons[0].BiasWeight;
    OldLN.Copy(NN.Layers[2].Neurons[0].Weights);

    NN.ApplyDecoupledWeightDecay(cRate);

    // (a) decayable weights: exact (1 - rate) scaling, up to single-precision
    // rounding of the multiply (weights are singles; 1 ulp ~ 6e-8 here).
    for I := 0 to OldFC.Size - 1 do
      AssertEquals('FC weight must scale exactly by (1-rate)',
        OldFC.FData[I] * (1 - cRate),
        NN.Layers[1].Neurons[0].Weights.FData[I], 1e-7);
    // (b) biases: never decayed.
    AssertEquals('Bias must not be decayed', OldBias,
      NN.Layers[1].Neurons[0].BiasWeight, 0);
    // (c) normalization layer (TNNetIdentityWithoutL2 descendant): skipped.
    for I := 0 to OldLN.Size - 1 do
      AssertEquals('LayerNorm parameter must not be decayed',
        OldLN.FData[I], NN.Layers[2].Neurons[0].Weights.FData[I], 0);
  finally
    OldFC.Free;
    OldLN.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralFit.TestAdamWZeroDecayMatchesAdam;
var
  NetA, NetB: TNNet;
  WA, WB: TNNetVolume;
  Adam: TNeuralOptimizerAdam;
  AdamW: TNeuralOptimizerAdamW;
  I: integer;
begin
  WA := nil;
  WB := nil;
  NetA := BuildFitNet();          // same seed -> identical init weights
  NetB := BuildFitNet();
  Adam := TNeuralOptimizerAdam.Create(0.9, 0.999, 1e-08);
  AdamW := TNeuralOptimizerAdamW.Create(0.9, 0.999, 1e-08, 0.0);
  try
    RunFitWithOptimizer(NetA, Adam, WA);
    RunFitWithOptimizer(NetB, AdamW, WB);

    AssertEquals('Weight vector size must match', WA.Size, WB.Size);
    // With WeightDecay = 0 the decay branch is skipped entirely, so the
    // computation sequence is identical to plain Adam: exact match.
    for I := 0 to WA.Size - 1 do
      AssertEquals('AdamW(wd=0) weights must match plain Adam exactly',
        WA.FData[I], WB.FData[I], 0);
  finally
    WA.Free;
    WB.Free;
    Adam.Free;
    AdamW.Free;
    NetA.Free;
    NetB.Free;
  end;
end;

procedure TTestNeuralFit.TestAdamWShrinksWeightsVsAdam;
var
  NetA, NetB: TNNet;
  WA, WB: TNNetVolume;
  Adam: TNeuralOptimizerAdam;
  AdamW: TNeuralOptimizerAdamW;
  NormA, NormB: TNeuralFloat;
  I: integer;
begin
  WA := nil;
  WB := nil;
  NetA := BuildFitNet();
  NetB := BuildFitNet();
  Adam := TNeuralOptimizerAdam.Create(0.9, 0.999, 1e-08);
  // Strong decay so the multiplicative shrinkage dominates the (identical)
  // gradient dynamics on this tiny run: per step factor (1 - 0.01*2.0).
  AdamW := TNeuralOptimizerAdamW.Create(0.9, 0.999, 1e-08, 2.0);
  try
    RunFitWithOptimizer(NetA, Adam, WA);
    RunFitWithOptimizer(NetB, AdamW, WB);

    NormA := 0;
    NormB := 0;
    for I := 0 to WA.Size - 1 do
      NormA := NormA + WA.FData[I] * WA.FData[I];
    for I := 0 to WB.Size - 1 do
      NormB := NormB + WB.FData[I] * WB.FData[I];
    AssertTrue('AdamW with wd>0 must end with smaller weight norm than Adam'
      + ' (' + FloatToStr(NormB) + ' vs ' + FloatToStr(NormA) + ')',
      NormB < NormA);
  finally
    WA.Free;
    WB.Free;
    Adam.Free;
    AdamW.Free;
    NetA.Free;
    NetB.Free;
  end;
end;

procedure TTestNeuralFit.TestAdamWTrainingLearns;
var
  Net: TNNet;
  W: TNNetVolume;
  AdamW: TNeuralOptimizerAdamW;
  ErrBefore, ErrAfter: TNeuralFloat;
begin
  W := nil;
  Net := BuildFitNet();
  AdamW := TNeuralOptimizerAdamW.Create(0.9, 0.999, 1e-08, 0.01);
  try
    ErrBefore := FitNetMSE(Net);
    RunFitWithOptimizer(Net, AdamW, W);
    ErrAfter := FitNetMSE(Net);
    AssertTrue('AdamW training must reduce the error ('
      + FloatToStr(ErrAfter) + ' vs ' + FloatToStr(ErrBefore) + ')',
      ErrAfter < ErrBefore);
  finally
    W.Free;
    AdamW.Free;
    Net.Free;
  end;
end;

procedure TTestNeuralFit.TestLabelSmoothingDefaultZero;
var
  Fit: TNeuralImageFit;
begin
  Fit := TNeuralImageFit.Create;
  try
    // Must default to 0 so existing training paths are unchanged.
    AssertEquals('LabelSmoothing should default to 0', 0.0,
      Fit.LabelSmoothing, 0);
    Fit.LabelSmoothing := 0.1;
    AssertEquals('LabelSmoothing should be settable', 0.1,
      Fit.LabelSmoothing, 1e-7);
  finally
    Fit.Free;
  end;
end;

procedure TTestNeuralFit.TestLabelSmoothingTargetMath;
var
  Fit: TNeuralImageFit;
  Target: TNNetVolume;
  I: integer;
const
  cEps: single = 0.1;
  cNumClasses = 4;
  cClassId = 2;
begin
  Fit := TNeuralImageFit.Create;
  Target := TNNetVolume.Create(cNumClasses, 1, 1);
  try
    Fit.LabelSmoothing := cEps;
    Target.SetClassForSoftMax(cClassId);
    Fit.ApplyLabelSmoothing(Target);
    // target = (1-eps)*onehot + eps/NumClasses
    for I := 0 to cNumClasses - 1 do
    begin
      if I = cClassId
        then AssertEquals('Smoothed true-class target',
          (1 - cEps) * 1 + cEps / cNumClasses, Target.FData[I], 1e-6)
        else AssertEquals('Smoothed off-class target',
          cEps / cNumClasses, Target.FData[I], 1e-6);
    end;
  finally
    Target.Free;
    Fit.Free;
  end;
end;

procedure TTestNeuralFit.TestLabelSmoothingZeroIsBitIdentical;
var
  Fit: TNeuralImageFit;
  Target, Reference: TNNetVolume;
  I: integer;
const
  cNumClasses = 10;
begin
  Fit := TNeuralImageFit.Create;
  Target := TNNetVolume.Create(cNumClasses, 1, 1);
  Reference := TNNetVolume.Create(cNumClasses, 1, 1);
  try
    Target.SetClassForSoftMax(7);
    Reference.Copy(Target);
    // LabelSmoothing = 0 (the default) must leave the target bit-for-bit
    // identical to the plain one-hot construction.
    Fit.ApplyLabelSmoothing(Target);
    for I := 0 to cNumClasses - 1 do
      AssertEquals('LabelSmoothing=0 must not change the target at all',
        Reference.FData[I], Target.FData[I], 0);
  finally
    Reference.Free;
    Target.Free;
    Fit.Free;
  end;
end;

constructor TAccumDataSource.Create(pMicroBatch, pPoolSize, pInDepth,
  pOutDepth: integer);
var
  S, D: integer;
begin
  inherited Create;
  FMicroBatch := pMicroBatch;
  SetLength(FPoolIn, pPoolSize);
  SetLength(FPoolOut, pPoolSize);
  // Deterministic content: independent of the global RNG so both runs see the
  // exact same samples regardless of how many times RefreshDropoutMask draws.
  for S := 0 to pPoolSize - 1 do
  begin
    FPoolIn[S] := TNNetVolume.Create(pInDepth, 1, 1);
    FPoolOut[S] := TNNetVolume.Create(pOutDepth, 1, 1);
    for D := 0 to pInDepth - 1 do
      FPoolIn[S].FData[D] := Sin(0.7 * S + 1.3 * D) * 0.5 + 0.5;
    for D := 0 to pOutDepth - 1 do
      FPoolOut[S].FData[D] := Cos(0.9 * S + 0.5 * D) * 0.5 + 0.5;
  end;
end;

destructor TAccumDataSource.Destroy;
var
  S: integer;
begin
  for S := 0 to High(FPoolIn) do
  begin
    FPoolIn[S].Free;
    FPoolOut[S].Free;
  end;
  inherited Destroy;
end;

procedure TAccumDataSource.GetPair(Idx, ThreadId: integer;
  vInput, vOutput: TNNetVolume);
var
  Global: integer;
begin
  // Idx is the 1-based within-micro-batch index; CurrentAccumulationStep is the
  // 0-based micro-batch number inside the accumulation group. Together they
  // address the global sample of an effective FMicroBatch*AccumulationSteps
  // batch. With AccumulationSteps = 1 this is just (Idx - 1), so a true big
  // batch and an accumulated batch enumerate the identical sample sequence.
  Global := FFit.CurrentAccumulationStep * FMicroBatch + (Idx - 1);
  vInput.Copy(FPoolIn[Global]);
  vOutput.Copy(FPoolOut[Global]);
end;

// Trains a fresh, deterministically-initialized net with the given micro-batch
// size and AccumulationSteps for Epochs epochs, returning the last-layer weight
// vector (live, no best-model reload) and the final training loss. The
// effective batch is always MicroBatch*AccumSteps and the pool/order is fixed,
// so two configs with the same product MUST converge to the same weights.
function TTestNeuralFit.RunAccumFit(MicroBatch, AccumSteps, Epochs: integer;
  out FinalLoss: TNeuralFloat): TNNetVolume;
var
  Net: TNNet;
  Fit: TNeuralFit;
  Source: TAccumDataSource;
  EffectiveBatch: integer;
begin
  EffectiveBatch := MicroBatch * AccumSteps;
  // Identical initial weights for every call.
  RandSeed := 424242;
  Net := TNNet.Create();
  Net.AddLayer([
    TNNetInput.Create(3),
    TNNetFullConnectLinear.Create(4),
    TNNetFullConnectLinear.Create(2)
  ]);
  // Plain SGD with no inertia keeps the step a pure sum of per-sample deltas,
  // so the summed-delta equivalence is exercised without momentum book-keeping.
  Net.SetLearningRate(0.01, 0.0);

  Source := TAccumDataSource.Create(MicroBatch, EffectiveBatch, 3, 2);
  Fit := TNeuralFit.Create;
  try
    Fit.HideMessages;
    Fit.Verbose := False;
    Fit.MaxThreadNum := 1;            // deterministic reduction order
    Fit.InitialLearningRate := 0.01;
    Fit.LearningRateDecay := 0;       // hold LR fixed
    Fit.StaircaseEpochs := 1;
    Fit.Inertia := 0.0;               // pure SGD, no momentum
    Fit.L2Decay := 0;                 // no weight decay term
    Fit.ClipNorm := 0;                // disable per-layer norm clipping...
    Fit.ClipDelta := 0;               // ...and delta clipping so deltas pass through raw
    Fit.MinBackpropagationError := 0;
    Fit.MinBackpropagationErrorProportion := 0; // backprop EVERY sample (no skip)
    Fit.LoadBestAtEnd := False;       // keep live trained weights
    Fit.AccumulationSteps := AccumSteps;
    Source.FFit := Fit;
    Fit.EnableDefaultLoss();
    // One optimizer step per epoch: the per-epoch loop runs
    // (TrainingCnt div BatchSize) = 1 RunTrainingBatch, and each RunTrainingBatch
    // runs AccumSteps micro-batches => exactly EffectiveBatch samples per step.
    Fit.FitLoading(Net, {TrainingCnt=}MicroBatch, 0, 0, {BatchSize=}MicroBatch,
      Epochs, {$IFDEF FPC}@{$ENDIF}Source.GetPair, nil, nil);
    FinalLoss := Fit.CurrentTrainingError;
    Result := TNNetVolume.Create();
    Result.Copy(Net.GetLastLayer.Neurons[0].Weights);
  finally
    Fit.Free;
    Source.Free;
    Net.Free;
  end;
end;

procedure TTestNeuralFit.TestAccumulationStepsDefaultsToOne;
var
  Fit: TNeuralFit;
begin
  Fit := TNeuralFit.Create;
  try
    AssertEquals('AccumulationSteps must default to 1 (today''s behaviour)',
      1, Fit.AccumulationSteps);
    AssertEquals('CurrentAccumulationStep must start at 0',
      0, Fit.CurrentAccumulationStep);
  finally
    Fit.Free;
  end;
end;

procedure TTestNeuralFit.TestAccumulationStepsClampsBelowOne;
var
  Fit: TNeuralFit;
begin
  Fit := TNeuralFit.Create;
  try
    Fit.AccumulationSteps := 0;
    AssertEquals('AccumulationSteps <= 0 must clamp to 1', 1,
      Fit.AccumulationSteps);
    Fit.AccumulationSteps := -5;
    AssertEquals('Negative AccumulationSteps must clamp to 1', 1,
      Fit.AccumulationSteps);
    Fit.AccumulationSteps := 4;
    AssertEquals('Valid AccumulationSteps must round-trip', 4,
      Fit.AccumulationSteps);
  finally
    Fit.Free;
  end;
end;

procedure TTestNeuralFit.TestAccumulationEqualsBigBatch;
var
  WAccum, WBig: TNNetVolume;
  LossAccum, LossBig: TNeuralFloat;
  I: integer;
const
  cMicroBatch = 3;
  cAccumSteps = 4;   // effective batch = 12
  cEpochs = 8;
begin
  WAccum := nil;
  WBig := nil;
  try
    // Accumulated: 4 micro-batches of 3 => effective batch 12 per optimizer step.
    WAccum := RunAccumFit(cMicroBatch, cAccumSteps, cEpochs, LossAccum);
    // True big batch: one batch of 12, AccumulationSteps = 1.
    WBig := RunAccumFit(cMicroBatch * cAccumSteps, 1, cEpochs, LossBig);

    AssertEquals('Weight vector size must match', WBig.Size, WAccum.Size);
    // The framework SUMS deltas across a batch (it never averages), so N
    // micro-batches of M produce the identical summed delta as one batch of
    // N*M. After many compounding steps the weights must coincide to tight
    // single-precision tolerance (only float-add ordering differs).
    for I := 0 to WBig.Size - 1 do
      AssertEquals('Accumulated weights must match true big-batch weights',
        WBig.FData[I], WAccum.FData[I], 1e-5);
    // Loss bookkeeping must also match: accumulation reports the loss over the
    // full effective batch, exactly like the true big batch.
    AssertEquals('Final training error must match the big-batch run',
      LossBig, LossAccum, 1e-5);
  finally
    WAccum.Free;
    WBig.Free;
  end;
end;

constructor TEMAStepProbe.Create(pFit: TNeuralFitBase);
begin
  inherited Create;
  FFit := pFit;
  Live := TNNetVolume.Create();
  Shadow := TNNetVolume.Create();
  HadShadow := False;
end;

destructor TEMAStepProbe.Destroy;
begin
  Live.Free;
  Shadow.Free;
  inherited Destroy;
end;

procedure TEMAStepProbe.AfterStep(Sender: TObject);
var
  N: TNNet;
begin
  // Snapshot the LIVE weights as they stand right after this step's update.
  Live.Copy(FFit.NN.GetLastLayer.Neurons[0].Weights);
  N := FFit.EMAShadowNet();
  if Assigned(N) then
  begin
    Shadow.Copy(N.GetLastLayer.Neurons[0].Weights);
    HadShadow := True;
  end;
end;

// Runs a short, deterministic Fit on Net with EMA configured by pEnable/pDecay.
// Captures the LAST-step LIVE and EMA SHADOW last-layer weights via an
// OnAfterStep probe (BEFORE the end-of-Fit FAvgWeight overwrite). Returns the
// live snapshot in WLive and, when EMA produced a shadow, the shadow in WShadow
// (nil otherwise). Mirrors RunFit's determinism recipe.
procedure RunFitEMA(Net: TNNet; pEnable: boolean; pDecay: TNeuralFloat;
  out WLive, WShadow: TNNetVolume);
var
  Fit: TNeuralFit;
  Pairs: TNNetVolumePairList;
  Probe: TEMAStepProbe;
begin
  WShadow := nil;
  Pairs := BuildFitPairs();
  RandSeed := 100;
  Fit := TNeuralFit.Create;
  Probe := TEMAStepProbe.Create(Fit);
  try
    Fit.HideMessages;
    Fit.Verbose := False;
    Fit.MaxThreadNum := 1;
    Fit.InitialLearningRate := 0.01;
    Fit.LearningRateDecay := 0;
    Fit.StaircaseEpochs := 1;
    Fit.LoadBestAtEnd := False;
    Fit.EnableEMA := pEnable;
    Fit.EMADecay := pDecay;
    Fit.OnAfterStep := {$IFDEF FPC}@{$ENDIF}Probe.AfterStep;
    Fit.Fit(Net, Pairs, nil, nil, 4, 20);
    WLive := TNNetVolume.Create();
    WLive.Copy(Probe.Live);
    if Probe.HadShadow then
    begin
      WShadow := TNNetVolume.Create();
      WShadow.Copy(Probe.Shadow);
    end;
  finally
    Probe.Free;
    Fit.Free;
    Pairs.Free;
  end;
end;

procedure TTestNeuralFit.TestEMADefaultsOff;
var
  Fit: TNeuralFit;
begin
  Fit := TNeuralFit.Create;
  try
    // EMA must be OPT-IN so the default training path is unchanged.
    AssertFalse('EnableEMA must default to false', Fit.EnableEMA);
    AssertTrue('EMAShadowNet must be nil before any update',
      Fit.EMAShadowNet() = nil);
    // ApplyEMAWeights is a no-op when EMA is disabled.
    AssertFalse('ApplyEMAWeights must be a no-op when EMA is off',
      Fit.ApplyEMAWeights());
    Fit.EnableEMA := True;
    AssertTrue('EnableEMA must be settable', Fit.EnableEMA);
    Fit.EMADecay := 0.9999;
    // EMADecay is a single, so compare at single precision.
    AssertEquals('EMADecay must round-trip', 0.9999, Fit.EMADecay, 1e-6);
  finally
    Fit.Free;
  end;
end;

procedure TTestNeuralFit.TestEMADecayZeroEqualsLive;
var
  Net: TNNet;
  WLive, WShadow: TNNetVolume;
  I: integer;
begin
  WLive := nil;
  WShadow := nil;
  Net := BuildFitNet();
  try
    // With decay = 0 the EMA degenerates to a plain copy: after the LAST update
    // shadow := 0*shadow + 1*live = live. So the shadow must equal the final
    // live weights exactly.
    RunFitEMA(Net, True, 0.0, WLive, WShadow);
    AssertTrue('Shadow net must exist after training with EMA on',
      Assigned(WShadow));
    AssertEquals('Shadow size must match live size', WLive.Size, WShadow.Size);
    for I := 0 to WLive.Size - 1 do
      AssertEquals('decay=0 shadow must equal the live weights exactly',
        WLive.FData[I], WShadow.FData[I], 0);
  finally
    WLive.Free;
    WShadow.Free;
    Net.Free;
  end;
end;

procedure TTestNeuralFit.TestEMAConvexBlend;
var
  NetInit, Net: TNNet;
  WInit, WLive, WShadow: TNNetVolume;
  I: integer;
  Lo, Hi, Sh: TNeuralFloat;
  SawStrictlyBetween: boolean;
begin
  WInit := nil;
  WLive := nil;
  WShadow := nil;
  // Snapshot the initialization weights (same seed as the trained net).
  NetInit := BuildFitNet();
  Net := BuildFitNet();
  try
    WInit := TNNetVolume.Create();
    WInit.Copy(NetInit.GetLastLayer.Neurons[0].Weights);

    // 0 < decay < 1 over several updates: the shadow is a convex blend of the
    // initial seed and the live weights. It must lie BETWEEN them and equal
    // neither (for at least one coordinate that actually moved).
    RunFitEMA(Net, True, 0.9, WLive, WShadow);
    AssertTrue('Shadow net must exist', Assigned(WShadow));

    SawStrictlyBetween := False;
    for I := 0 to WLive.Size - 1 do
    begin
      Lo := Min(WInit.FData[I], WLive.FData[I]);
      Hi := Max(WInit.FData[I], WLive.FData[I]);
      Sh := WShadow.FData[I];
      // Shadow stays within the [init, live] interval (small epsilon for fp).
      AssertTrue('EMA shadow must lie within [init, live]',
        (Sh >= Lo - 1e-6) and (Sh <= Hi + 1e-6));
      // Strict blend: for a coordinate that moved, the shadow differs from BOTH
      // endpoints (it lags the live weights but has left the init).
      if (Abs(WLive.FData[I] - WInit.FData[I]) > 1e-4) then
        if (Abs(Sh - WLive.FData[I]) > 1e-7) and
           (Abs(Sh - WInit.FData[I]) > 1e-7) then
          SawStrictlyBetween := True;
    end;
    AssertTrue('EMA shadow must be a STRICT blend (not equal to init or live) '
      + 'for at least one moved weight', SawStrictlyBetween);
  finally
    WInit.Free;
    WLive.Free;
    WShadow.Free;
    NetInit.Free;
    Net.Free;
  end;
end;

procedure TTestNeuralFit.TestEMAApplyRestoreRoundTrip;
var
  Net: TNNet;
  Pairs: TNNetVolumePairList;
  Fit: TNeuralFit;
  Before, Swapped, After: TNNetVolume;
  ShadowRef: TNNetVolume;
  I: integer;
  Applied: boolean;
begin
  Before := nil;
  Swapped := nil;
  After := nil;
  ShadowRef := nil;
  Net := BuildFitNet();
  Pairs := BuildFitPairs();
  Fit := TNeuralFit.Create;
  try
    Fit.HideMessages;
    Fit.Verbose := False;
    Fit.MaxThreadNum := 1;
    Fit.InitialLearningRate := 0.01;
    Fit.LearningRateDecay := 0;
    Fit.StaircaseEpochs := 1;
    Fit.LoadBestAtEnd := False;
    Fit.EnableEMA := True;
    Fit.EMADecay := 0.9; // shadow != live so the swap is observable
    RandSeed := 100;
    Fit.Fit(Net, Pairs, nil, nil, 4, 20);

    // Capture the live training weights before any swap.
    Before := TNNetVolume.Create();
    Before.Copy(Net.GetLastLayer.Neurons[0].Weights);
    // Capture what the shadow holds (the expected post-swap content).
    ShadowRef := TNNetVolume.Create();
    ShadowRef.Copy(Fit.EMAShadowNet().GetLastLayer.Neurons[0].Weights);

    // Swap EMA weights into the live net.
    Applied := Fit.ApplyEMAWeights();
    AssertTrue('ApplyEMAWeights must succeed when EMA is initialized', Applied);
    Swapped := TNNetVolume.Create();
    Swapped.Copy(Net.GetLastLayer.Neurons[0].Weights);
    for I := 0 to Swapped.Size - 1 do
      AssertEquals('After swap the live net must hold the EMA shadow weights',
        ShadowRef.FData[I], Swapped.FData[I], 0);

    // A nested ApplyEMAWeights must be ignored (returns false, no change).
    AssertFalse('Nested ApplyEMAWeights must be ignored',
      Fit.ApplyEMAWeights());

    // Restore: the live training weights must be bit-identical to before.
    Fit.RestoreLiveWeights();
    After := TNNetVolume.Create();
    After.Copy(Net.GetLastLayer.Neurons[0].Weights);
    AssertEquals('Restore size must match', Before.Size, After.Size);
    for I := 0 to Before.Size - 1 do
      AssertEquals('Apply-then-restore must leave LIVE weights bit-identical',
        Before.FData[I], After.FData[I], 0);
  finally
    Before.Free;
    Swapped.Free;
    After.Free;
    ShadowRef.Free;
    Fit.Free;
    Pairs.Free;
    Net.Free;
  end;
end;

procedure TTestNeuralFit.TestEMADisabledIsBitIdentical;
var
  NetA, NetB, NetOn: TNNet;
  WA, WB, WOn, DummyA, DummyB, ShadowOn: TNNetVolume;
  I: integer;
  ErrBeforeOn, ErrAfterOn: TNeuralFloat;
begin
  WA := nil; WB := nil; WOn := nil;
  DummyA := nil; DummyB := nil; ShadowOn := nil;
  NetA := BuildFitNet();
  NetB := BuildFitNet();    // same seed -> identical init
  NetOn := BuildFitNet();
  try
    // (1) Zero behaviour change with EMA OFF (the default): two EMA-disabled
    // runs of the same net/data must be BIT-FOR-BIT identical. The EMA code
    // path is fully short-circuited when EnableEMA is false, so adding the
    // feature does not perturb the default training path at all.
    RunFitEMA(NetA, False, 0.999, WA, DummyA);
    RunFitEMA(NetB, False, 0.999, WB, DummyB);
    AssertTrue('No shadow must exist with EMA off', DummyA = nil);
    AssertTrue('No shadow must exist with EMA off', DummyB = nil);
    AssertEquals('Live weight size must match', WA.Size, WB.Size);
    for I := 0 to WA.Size - 1 do
      AssertEquals('EMA-off must be bit-identical run-to-run '
        + '(default path unchanged by the feature)',
        WA.FData[I], WB.FData[I], 0);

    // (2) EMA is a side-channel that never feeds back into the live weights or
    // deltas (the math is untouched; only the one lazy shadow clone draws from
    // the global RNG, which can reorder the batch shuffle). So an EMA-ON run
    // must still LEARN normally: the live error after training is well below
    // the error before training.
    ErrBeforeOn := FitNetMSE(NetOn);
    RunFitEMA(NetOn, True, 0.999, WOn, ShadowOn);
    ErrAfterOn := FitNetMSE(NetOn);
    AssertTrue('A shadow must exist when EMA is on', Assigned(ShadowOn));
    AssertTrue('EMA-on training must still reduce the error ('
      + FloatToStr(ErrAfterOn) + ' vs ' + FloatToStr(ErrBeforeOn) + ')',
      ErrAfterOn < ErrBeforeOn);
  finally
    WA.Free; WB.Free; WOn.Free;
    DummyA.Free; DummyB.Free; ShadowOn.Free;
    NetA.Free; NetB.Free; NetOn.Free;
  end;
end;

procedure TTestNeuralFit.TestParamGroupDefaultsOff;
var
  Fit: TNeuralFit;
begin
  // The parameter-group feature must be OFF by default so existing training
  // paths are unchanged.
  Fit := TNeuralFit.Create();
  try
    AssertFalse('ExcludeBiasAndNormFromWeightDecay must default OFF',
      Fit.ExcludeBiasAndNormFromWeightDecay);
    AssertEquals('NormAndBiasLearningRateMul must default to 1.0',
      1.0, Fit.NormAndBiasLearningRateMul, 0);
  finally
    Fit.Free;
  end;
end;

procedure TTestNeuralFit.TestL2DecayDefaultDecaysBias;
var
  NN: TNNet;
  OldW, OldB, Factor: TNeuralFloat;
const
  cL2 = 0.1;
  cLR = 0.5;
begin
  // DEFAULT (off) path: ComputeL2Decay() / ComputeL2Decay(False) must be
  // bit-identical to the legacy behaviour, which shrinks BOTH weights AND the
  // bias by (1 - L2Decay*LearningRate).
  RandSeed := 424242;
  NN := TNNet.Create();
  try
    NN.AddLayer(TNNetInput.Create(4, 1, 1));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    NN.SetL2Decay(cL2);
    NN.SetLearningRate(cLR, 0.9);
    Factor := 1 - (cL2 * cLR);

    OldW := NN.Layers[1].Neurons[0].Weights.FData[0];
    OldB := NN.Layers[1].Neurons[0].BiasWeight;

    NN.ComputeL2Decay(False); // ExcludeBias = false == legacy path

    AssertEquals('Default path must shrink weight by (1-L2*LR)',
      OldW * Factor, NN.Layers[1].Neurons[0].Weights.FData[0], 1e-7);
    AssertEquals('Default path must ALSO shrink the bias (legacy behaviour)',
      OldB * Factor, NN.Layers[1].Neurons[0].BiasWeight, 1e-7);
  finally
    NN.Free;
  end;
end;

procedure TTestNeuralFit.TestL2DecayExcludeBiasKeepsBias;
var
  NN: TNNet;
  OldW, OldB, OldLN, Factor: TNeuralFloat;
  I: integer;
  OldWAll: TNNetVolume;
const
  cL2 = 0.1;
  cLR = 0.5;
begin
  // PARAMETER-GROUP path: with ExcludeBias = true the matrix weights are still
  // decayed exactly by (1 - L2*LR), but the bias term receives NO shrinkage,
  // and the normalization layer's gain is untouched as well.
  RandSeed := 424242;
  NN := TNNet.Create();
  OldWAll := TNNetVolume.Create();
  try
    NN.AddLayer(TNNetInput.Create(4, 1, 1));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    NN.AddLayer(TNNetLayerNorm.Create());
    NN.SetL2Decay(cL2);
    NN.SetLearningRate(cLR, 0.9);
    Factor := 1 - (cL2 * cLR);

    OldWAll.Copy(NN.Layers[1].Neurons[0].Weights);
    OldW := OldWAll.FData[0];
    OldB := NN.Layers[1].Neurons[0].BiasWeight;
    OldLN := NN.Layers[2].Neurons[0].Weights.FData[0];

    NN.ComputeL2Decay(True); // ExcludeBias

    // (a) matrix weights: still decayed exactly.
    for I := 0 to OldWAll.Size - 1 do
      AssertEquals('Excluded path must still decay matrix weights',
        OldWAll.FData[I] * Factor,
        NN.Layers[1].Neurons[0].Weights.FData[I], 1e-7);
    AssertEquals('Weight[0] sanity', OldW * Factor,
      NN.Layers[1].Neurons[0].Weights.FData[0], 1e-7);
    // (b) bias: NO shrinkage (the whole point of the param group).
    AssertEquals('Bias must NOT be decayed when excluded', OldB,
      NN.Layers[1].Neurons[0].BiasWeight, 0);
    // (c) norm-layer gain: untouched.
    AssertEquals('Norm-layer gain must NOT be decayed', OldLN,
      NN.Layers[2].Neurons[0].Weights.FData[0], 0);
  finally
    OldWAll.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralFit.TestNormLayerLearningRateMultiplier;
var
  NN: TNNet;
  Scaled: integer;
const
  cLR = 0.5;
  cMul = 0.1;
begin
  // The per-group LR multiplier scales ONLY normalization layers that carry
  // trainable neurons; ordinary weight layers keep the base learning rate.
  RandSeed := 424242;
  NN := TNNet.Create();
  try
    NN.AddLayer(TNNetInput.Create(4, 1, 1));
    NN.AddLayer(TNNetFullConnectLinear.Create(3));
    NN.AddLayer(TNNetLayerNorm.Create());
    NN.AddLayer(TNNetFullConnectLinear.Create(2));
    NN.SetLearningRate(cLR, 0.9);

    Scaled := NN.ScaleNormLayerLearningRate(cMul);

    AssertEquals('Exactly one norm layer must be scaled', 1, Scaled);
    AssertEquals('FullConnect LR must stay at base', cLR,
      NN.Layers[1].LearningRate, 0);
    AssertEquals('Norm-layer LR must be multiplied', cLR * cMul,
      NN.Layers[2].LearningRate, 1e-7);
    AssertEquals('Second FullConnect LR must stay at base', cLR,
      NN.Layers[3].LearningRate, 0);

    // Mul = 1 is a no-op and reports zero scaled layers.
    NN.SetLearningRate(cLR, 0.9);
    AssertEquals('Mul=1 must be a no-op', 0,
      NN.ScaleNormLayerLearningRate(1.0));
    AssertEquals('Norm-layer LR unchanged by no-op', cLR,
      NN.Layers[2].LearningRate, 0);
  finally
    NN.Free;
  end;
end;

procedure TTestNeuralFit.TestBatchAugDefaultsOff;
var
  Fit: TNeuralImageFit;
begin
  Fit := TNeuralImageFit.Create;
  try
    // The batch-level mix must be OPT-IN so the default training path is
    // unchanged. Defaults: disabled, Beta(1,1) (=Uniform), every sample.
    AssertTrue('BatchAugMode must default to bamNone',
      Fit.BatchAugMode = bamNone);
    AssertEquals('BatchAugAlpha must default to 1.0', 1.0,
      Fit.BatchAugAlpha, 0);
    AssertEquals('BatchAugProb must default to 1.0', 1.0,
      Fit.BatchAugProb, 0);
    Fit.BatchAugMode := bamMixup;
    AssertTrue('BatchAugMode must round-trip', Fit.BatchAugMode = bamMixup);
    Fit.BatchAugMode := bamCutMix;
    AssertTrue('BatchAugMode must round-trip', Fit.BatchAugMode = bamCutMix);
    Fit.BatchAugAlpha := 0.2;
    AssertEquals('BatchAugAlpha must round-trip', 0.2, Fit.BatchAugAlpha, 1e-7);
  finally
    Fit.Free;
  end;
end;

procedure TTestNeuralFit.TestMixedSoftTargetSumsToOne;
var
  Fit: TNeuralImageFit;
  Target: TNNetVolume;
  I, K: integer;
  Sum, Lambda: TNeuralFloat;
const
  cNumClasses = 10;
begin
  // The mixup/CutMix SOFT target is a convex blend of two one-hot rows; under
  // the softmax convention (the default) every produced row must sum to 1, for
  // any lambda in [0,1] and any pair of (distinct) class ids.
  Fit := TNeuralImageFit.Create;
  Target := TNNetVolume.Create(cNumClasses, 1, 1);
  try
    for K := 0 to 6 do
    begin
      Lambda := K / 6.0; // sweep 0, 1/6, ..., 1
      Fit.BuildMixedSoftTarget(Target, 3, 7, Lambda);
      Sum := 0;
      for I := 0 to cNumClasses - 1 do Sum := Sum + Target.FData[I];
      AssertEquals('Soft target row must sum to 1 (lambda=' +
        FloatToStr(Lambda) + ')', 1.0, Sum, 1e-6);
      // The two mixed classes carry exactly lambda / (1-lambda); all others 0.
      AssertEquals('TagA weight must equal lambda', Lambda, Target.FData[3], 1e-6);
      AssertEquals('TagB weight must equal 1-lambda', 1.0 - Lambda,
        Target.FData[7], 1e-6);
      AssertEquals('Unmixed class must be 0', 0.0, Target.FData[0], 0);
    end;
  finally
    Target.Free;
    Fit.Free;
  end;
end;

procedure TTestNeuralFit.TestMixedSoftTargetLambdaOneIsOneHot;
var
  Fit: TNeuralImageFit;
  Mixed, Reference: TNNetVolume;
  I: integer;
const
  cNumClasses = 10;
  cTagA = 4;
  cTagB = 9;
begin
  // lambda = 1 must reduce EXACTLY to the unaugmented one-hot target for TagA,
  // bit-for-bit identical to SetClassForSoftMax(TagA). This is the "lam=1
  // reduces exactly to the unaugmented batch" guarantee for the softmax path.
  Fit := TNeuralImageFit.Create;
  Mixed := TNNetVolume.Create(cNumClasses, 1, 1);
  Reference := TNNetVolume.Create(cNumClasses, 1, 1);
  try
    Reference.SetClassForSoftMax(cTagA);
    Fit.BuildMixedSoftTarget(Mixed, cTagA, cTagB, 1.0);
    for I := 0 to cNumClasses - 1 do
      AssertEquals('lambda=1 soft target must be bit-identical to one-hot(TagA)',
        Reference.FData[I], Mixed.FData[I], 0);
  finally
    Reference.Free;
    Mixed.Free;
    Fit.Free;
  end;
end;

procedure TTestNeuralFit.TestMixedSoftTargetSameTag;
var
  Fit: TNeuralImageFit;
  Mixed, Reference: TNNetVolume;
  I: integer;
  Sum, Lambda: TNeuralFloat;
const
  cNumClasses = 5;
  cTag = 2;
begin
  // CutMix can pair a sample with a partner of the SAME class. The blend
  // lambda*onehot(t)+(1-lambda)*onehot(t) must collapse back to a clean one-hot
  // (the two weights add up on the same index) and still sum to 1.
  Fit := TNeuralImageFit.Create;
  Mixed := TNNetVolume.Create(cNumClasses, 1, 1);
  Reference := TNNetVolume.Create(cNumClasses, 1, 1);
  try
    Reference.SetClassForSoftMax(cTag);
    Lambda := 0.37;
    Fit.BuildMixedSoftTarget(Mixed, cTag, cTag, Lambda);
    Sum := 0;
    for I := 0 to cNumClasses - 1 do Sum := Sum + Mixed.FData[I];
    AssertEquals('Same-tag soft target must still sum to 1', 1.0, Sum, 1e-6);
    for I := 0 to cNumClasses - 1 do
      AssertEquals('Same-tag soft target must collapse to one-hot',
        Reference.FData[I], Mixed.FData[I], 1e-6);
  finally
    Reference.Free;
    Mixed.Free;
    Fit.Free;
  end;
end;

// Builds a tiny, easily separable 2-class image dataset: class 0 images are
// (mostly) dark, class 1 images are (mostly) bright. SizeImgX/Y small so the
// run is fast and fits well under the test memory/time budget.
function BuildTinyImageSet(pCount: integer): TNNetVolumeList;
var
  I, X, Y, D, Cls: integer;
  V: TNNetVolume;
  Base: TNeuralFloat;
const
  // Must exceed TNeuralImageFit's default MaxCropSize (8) so the built-in
  // random crop/resize leaves a non-degenerate region.
  cSize = 16;
begin
  Result := TNNetVolumeList.Create();
  for I := 0 to pCount - 1 do
  begin
    Cls := I mod 2;
    V := TNNetVolume.Create(cSize, cSize, 3);
    if Cls = 0 then Base := -0.6 else Base := 0.6;
    for X := 0 to cSize - 1 do
      for Y := 0 to cSize - 1 do
        for D := 0 to 2 do
          // small deterministic per-pixel jitter keeps classes separable but
          // not perfectly constant.
          V[X, Y, D] := Base + 0.05 * Sin(0.3 * X + 0.7 * Y + 1.1 * D + I);
    V.Tag := Cls;
    Result.Add(V);
  end;
end;

// Accuracy of an image net over a volume list (argmax == Tag).
function ImageSetAccuracy(NN: TNNet; pList: TNNetVolumeList): TNeuralFloat;
var
  I, Hit: integer;
  Output: TNNetVolume;
begin
  Hit := 0;
  Output := TNNetVolume.Create();
  try
    for I := 0 to pList.Count - 1 do
    begin
      NN.Compute(pList[I]);
      NN.GetOutput(Output);
      if Output.GetClass() = pList[I].Tag then Inc(Hit);
    end;
    Result := Hit / pList.Count;
  finally
    Output.Free;
  end;
end;

// Shared body for the end-to-end convergence tests: a tiny TNeuralImageFit run
// with the given batch-level augmentation mode ENABLED must train without
// crashing and reach high accuracy on a trivially separable set. This exercises
// the in-loop batch-level wiring (partner sampling, the mixup MixVolumes blend
// or the CutMix patch paste + area-fraction lambda, and the soft-target
// rewrite) on the real training path.
function RunImageFitConverges(Mode: TNeuralBatchAugMode): TNeuralFloat;
var
  NN: TNNet;
  Training: TNNetVolumeList;
  Fit: TNeuralImageFit;
  OldMask: TFPUExceptionMask;
begin
  // Mask FP exceptions like a real training loop (softmax/log can transiently
  // touch exInvalidOp); restored in the finally block.
  OldMask := GetExceptionMask;
  SetExceptionMask(OldMask + [exInvalidOp, exOverflow, exZeroDivide,
    exDenormalized, exUnderflow, exPrecision]);
  RandSeed := 424242;
  NN := TNNet.Create();
  NN.AddLayer([
    TNNetInput.Create(16, 16, 3),
    TNNetConvolutionReLU.Create(8, 3, 1, 1, 0),
    TNNetMaxPool.Create(2),
    TNNetFullConnectReLU.Create(16),
    TNNetFullConnectLinear.Create(2),
    TNNetSoftMax.Create()
  ]);

  Training := BuildTinyImageSet(40);
  Fit := TNeuralImageFit.Create;
  try
    Fit.HideMessages;
    Fit.Verbose := False;
    Fit.MaxThreadNum := 1;
    Fit.InitialLearningRate := 0.01;
    Fit.LearningRateDecay := 0;
    Fit.StaircaseEpochs := 1;
    Fit.LoadBestAtEnd := False;
    // Turn ON the batch-level augmentation under test.
    Fit.BatchAugMode := Mode;
    Fit.BatchAugAlpha := 0.2; // typical mixup/CutMix alpha
    RandSeed := 100;
    Fit.Fit(NN, Training, nil, nil, 2, 16, 30);

    Result := ImageSetAccuracy(NN, Training);
  finally
    SetExceptionMask(OldMask);
    Fit.Free;
    Training.Free;
    NN.Free;
  end;
end;

procedure TTestNeuralFit.TestMixupImageFitConverges;
var Acc: TNeuralFloat;
begin
  Acc := RunImageFitConverges(bamMixup);
  AssertTrue('Mixup image-fit must reach high accuracy (' + FloatToStr(Acc) + ')',
    Acc >= 0.9);
end;

procedure TTestNeuralFit.TestCutMixImageFitConverges;
var Acc: TNeuralFloat;
begin
  Acc := RunImageFitConverges(bamCutMix);
  AssertTrue('CutMix image-fit must reach high accuracy (' + FloatToStr(Acc) + ')',
    Acc >= 0.9);
end;

// Trains the BuildFitPairs net for one epoch (one batch of 4) with an optional
// OutputErrorFn hook and returns the trained last-layer weights.
function RunOutputErrorFit(LearningRate: TNeuralFloat;
  Scaler: TOutputErrorScaler; out InitialW: TNNetVolume): TNNetVolume;
var
  Net: TNNet;
  Fit: TNeuralFit;
  Pairs: TNNetVolumePairList;
begin
  RandSeed := 424242;
  Net := TNNet.Create();
  Net.AddLayer([
    TNNetInput.Create(2),
    TNNetFullConnectLinear.Create(3),
    TNNetFullConnectLinear.Create(1)
  ]);
  InitialW := TNNetVolume.Create();
  InitialW.Copy(Net.GetLastLayer.Neurons[0].Weights);
  Pairs := BuildFitPairs();
  RandSeed := 100;
  Fit := TNeuralFit.Create;
  try
    Fit.HideMessages;
    Fit.Verbose := False;
    Fit.MaxThreadNum := 1;
    Fit.InitialLearningRate := LearningRate;
    Fit.LearningRateDecay := 0;
    Fit.StaircaseEpochs := 1;
    Fit.Inertia := 0.0;
    Fit.L2Decay := 0;
    Fit.ClipNorm := 0;
    Fit.ClipDelta := 0;
    Fit.MinBackpropagationError := 0;
    Fit.MinBackpropagationErrorProportion := 0;
    Fit.LoadBestAtEnd := False;
    if Assigned(Scaler) then
      Fit.OutputErrorFn := {$IFDEF FPC}@{$ENDIF}Scaler.ScaleError;
    Fit.Fit(Net, Pairs, nil, nil, {BatchSize=}4, {Epochs=}1);
    Result := TNNetVolume.Create();
    Result.Copy(Net.GetLastLayer.Neurons[0].Weights);
  finally
    Fit.Free;
    Pairs.Free;
    Net.Free;
  end;
end;

// Plain SGD deltas are linear in the output error and in the learning rate, so
// a hook that doubles the error at LR must land exactly on the plain LR*2 step.
procedure TTestNeuralFit.TestOutputErrorFnDrivesTheStep;
var
  Scaler: TOutputErrorScaler;
  WHook, WRef, WInitHook, WInitRef: TNNetVolume;
  I: integer;
begin
  Scaler := TOutputErrorScaler.Create;
  WHook := nil; WRef := nil; WInitHook := nil; WInitRef := nil;
  try
    Scaler.Factor := 2.0;
    Scaler.CallCount := 0;
    WHook := RunOutputErrorFit(0.01, Scaler, WInitHook);
    WRef := RunOutputErrorFit(0.02, nil, WInitRef);
    // The (0,0) sample has zero error at init and is skipped by the
    // MinBackpropagationError gate, so up to one call per other sample.
    AssertTrue('the hook ran: ' + IntToStr(Scaler.CallCount),
      Scaler.CallCount > 0);
    AssertEquals('weight vector sizes', WRef.Size, WHook.Size);
    AssertTrue('the step moved the weights',
      WRef.GetDistanceSqr(WInitRef) > 1e-10);
    for I := 0 to WRef.Size - 1 do
      AssertEquals('hooked step = reference step at weight ' + IntToStr(I),
        WRef.FData[I], WHook.FData[I], 1e-6);
  finally
    Scaler.Free;
    WHook.Free;
    WRef.Free;
    WInitHook.Free;
    WInitRef.Free;
  end;
end;

procedure TStopAtStepCallback.OnStepEnd(Sender: TNeuralFitBase; GlobalStep: integer);
begin
  if GlobalStep >= StopStep then Sender.ShouldQuit := True;
end;

var
  GQuitTestHits: boolean;

function QuitTestHit(A, B: TNNetVolume; ThreadId: integer): boolean;
begin
  Result := GQuitTestHits;
end;

function ReadTextFile(const FileName: string): string;
var
  Lines: TStringList;
begin
  Lines := TStringList.Create;
  try
    Lines.LoadFromFile(FileName);
    Result := Lines.Text;
  finally
    Lines.Free;
  end;
end;

procedure TQuitAfterBestCallback.OnEpochEnd(Sender: TNeuralFitBase; Epoch: integer);
begin
  if Epoch <> 1 then Exit;
  GQuitTestHits := False;
  BestFile := ReadTextFile(FileName);
  BestWeights.Copy(Sender.AvgNN.GetLastLayer.Neurons[0].Weights);
end;

procedure TQuitAfterBestCallback.OnStepEnd(Sender: TNeuralFitBase; GlobalStep: integer);
begin
  if Sender.CurrentEpoch = 2 then Sender.ShouldQuit := True;
end;

// Epoch 1 sets the validation record, epoch 2 misses, epoch 3 is stopped after
// one of its two steps: the checkpoint and the final net must stay from epoch 1.
procedure TTestNeuralFit.TestStopKeepsBestCheckpoint;
var
  Net: TNNet;
  Fit: TNeuralFit;
  Pairs: TNNetVolumePairList;
  Quitter: TQuitAfterBestCallback;
  Base: string;
begin
  Base := GetTempDir(False) + 'testneuralfit-stop-best';
  Pairs := BuildFitPairs();
  RandSeed := 100;
  Net := TNNet.Create();
  Net.AddLayer([TNNetInput.Create(2), TNNetFullConnectReLU.Create(4),
    TNNetFullConnectLinear.Create(1)]);
  Fit := TNeuralFit.Create;
  Quitter := TQuitAfterBestCallback.Create;
  Quitter.BestWeights := TNNetVolume.Create();
  try
    Quitter.FileName := Base + '.nn';
    Fit.AddCallback(Quitter);
    Fit.HideMessages;
    Fit.Verbose := False;
    Fit.MaxThreadNum := 1;
    Fit.FileNameBase := Base;
    Fit.InitialLearningRate := 0.1;
    Fit.LearningRateDecay := 0;
    Fit.TargetAccuracy := 2;
    Fit.LoadBestAtEnd := True;
    Fit.InferHitFn := @QuitTestHit;
    GQuitTestHits := True;
    Fit.Fit(Net, Pairs, Pairs, nil, 2, 10);
    AssertEquals('Fit must stop in epoch 3', 3, Fit.CurrentEpoch);
    AssertTrue('A stop must not overwrite the best checkpoint',
      ReadTextFile(Quitter.FileName) = Quitter.BestFile);
    AssertTrue('LoadBestAtEnd must load the epoch 1 weights',
      Net.GetLastLayer.Neurons[0].Weights.GetDistanceSqr(Quitter.BestWeights) < 1e-8);
  finally
    Fit.Free;
    Quitter.BestWeights.Free;
    Quitter.Free;
    Net.Free;
    Pairs.Free;
    DeleteFile(Base + '.nn');
    DeleteFile(Base + '.csv');
  end;
end;

// One epoch of an 8x8x3 two-class net on 32 fixed Gaussian images, augmentation
// off, one thread, stopped after StopStep steps; the caller frees the result.
function RunImageAccumFit(BatchSize, AccumSteps, StopStep: integer): TNNet;
var
  Training: TNNetVolumeList;
  V: TNNetVolume;
  Fit: TNeuralImageFit;
  Stopper: TStopAtStepCallback;
  I: integer;
begin
  RandSeed := 77;
  Training := TNNetVolumeList.Create();
  for I := 0 to 31 do
  begin
    V := TNNetVolume.Create(8, 8, 3);
    V.RandomizeGaussian();
    V.Tag := I mod 2;
    if V.Tag = 1 then V.Add(0.5);
    Training.Add(V);
  end;
  RandSeed := 4242;
  Result := TNNet.Create();
  Result.AddLayer([TNNetInput.Create(8, 8, 3), TNNetFullConnectReLU.Create(8),
    TNNetFullConnectLinear.Create(2), TNNetSoftMax.Create()]);
  Fit := TNeuralImageFit.Create;
  Stopper := TStopAtStepCallback.Create;
  try
    Stopper.StopStep := StopStep;
    Fit.AddCallback(Stopper);
    Fit.HideMessages;
    Fit.Verbose := False;
    Fit.MaxThreadNum := 1;
    Fit.HasFlipX := False;
    Fit.HasMakeGray := False;
    Fit.HasResizing := False;
    Fit.MaxCropSize := 0;
    Fit.InitialLearningRate := 0.05;
    Fit.LearningRateDecay := 0;
    Fit.Inertia := 0.0;               // pure SGD, as in RunAccumFit
    Fit.L2Decay := 0;
    Fit.ClipNorm := 0;
    Fit.ClipDelta := 0;
    Fit.MinBackpropagationError := 0;
    Fit.MinBackpropagationErrorProportion := 0;
    Fit.LoadBestAtEnd := False;
    Fit.AvgWeightEpochCount := 1;     // final weights = live weights
    Fit.AccumulationSteps := AccumSteps;
    RandSeed := 9;
    Fit.Fit(Result, Training, nil, nil, 2, BatchSize, 1);
  finally
    Fit.Free;
    Stopper.Free;
    Training.Free;
  end;
end;

procedure TTestNeuralFit.TestImageFitAccumulationEqualsBigBatch;
var
  NetAccum, NetBig: TNNet;
  L, N, W: integer;
begin
  // Both runs take 4 optimizer steps over the same 32 random draws: 4 x 2
  // micro-batches of 2 per step vs the full epoch of 4 batches of 8.
  NetAccum := RunImageAccumFit(2, 4, 4);
  NetBig := RunImageAccumFit(8, 1, 4);
  try
    for L := 0 to NetBig.GetLastLayerIdx() do
      for N := 0 to NetBig.Layers[L].Neurons.Count - 1 do
        for W := 0 to NetBig.Layers[L].Neurons[N].Weights.Size - 1 do
          AssertEquals('Accumulated image-fit weights must match big-batch weights',
            NetBig.Layers[L].Neurons[N].Weights.FData[W],
            NetAccum.Layers[L].Neurons[N].Weights.FData[W], 1e-5);
  finally
    NetAccum.Free;
    NetBig.Free;
  end;
end;

// FitLoading on the deterministic TAccumDataSource pool with the given
// ChannelShiftRate; returns the last-layer weights (owned by the caller).
function RunChannelShiftFit(ChannelShiftRate: TNeuralFloat): TNNetVolume;
var
  Net: TNNet;
  Fit: TNeuralFit;
  Source: TAccumDataSource;
begin
  RandSeed := 424242;
  Net := TNNet.Create();
  Net.AddLayer([
    TNNetInput.Create(3),
    TNNetFullConnectLinear.Create(4),
    TNNetFullConnectLinear.Create(2)
  ]);
  Source := TAccumDataSource.Create(4, 4, 3, 2);
  Fit := TNeuralFit.Create;
  try
    Fit.HideMessages;
    Fit.Verbose := False;
    Fit.MaxThreadNum := 1;
    Fit.InitialLearningRate := 0.01;
    Fit.LearningRateDecay := 0;
    Fit.LoadBestAtEnd := False;
    Fit.ChannelShiftRate := ChannelShiftRate;
    Source.FFit := Fit;
    RandSeed := 9;
    Fit.FitLoading(Net, 4, 0, 0, 4, 32,
      {$IFDEF FPC}@{$ENDIF}Source.GetPair, nil, nil);
    Result := TNNetVolume.Create();
    Result.Copy(Net.GetLastLayer.Neurons[0].Weights);
  finally
    Fit.Free;
    Source.Free;
    Net.Free;
  end;
end;

procedure TTestNeuralFit.TestChannelShiftRateBoundsMultiplier;
var
  WOff, WTiny, WLarge: TNNetVolume;
  I: integer;
begin
  WOff := RunChannelShiftFit(0);
  WTiny := RunChannelShiftFit(1e-6);
  WLarge := RunChannelShiftFit(0.9);
  try
    // A multiplier in [1-rate, 1+rate] with rate 1e-6 leaves the inputs, and so
    // the trained weights, all but unchanged.
    for I := 0 to WOff.Size - 1 do
      AssertEquals('ChannelShiftRate=1e-6 must train like ChannelShiftRate=0',
        WOff.FData[I], WTiny.FData[I], 1e-6);
    AssertTrue('ChannelShiftRate=0.9 must change the trained weights',
      WLarge.GetDistanceSqr(WTiny) > 1e-8);
  finally
    WOff.Free;
    WTiny.Free;
    WLarge.Free;
  end;
end;

// Two different pictures one after the other: the second answer must not carry
// the first one's output, so it equals a fresh copy of the network's answer.
procedure TTestNeuralFit.TestClassifyImageIgnoresThePreviousAnswer;
var
  Net, FreshNet: TNNet;
  Fit: TNeuralImageFit;
  PictureA, PictureB, AnswerAfterA, FreshAnswer: TNNetVolume;
  I: integer;
begin
  RandSeed := 31;
  Net := TNNet.Create();
  Net.AddLayer([TNNetInput.Create(16, 16, 3), TNNetFullConnectLinear.Create(4),
    TNNetSoftMax.Create()]);
  FreshNet := Net.Clone();
  PictureA := TNNetVolume.Create(16, 16, 3);
  PictureB := TNNetVolume.Create(16, 16, 3);
  AnswerAfterA := TNNetVolume.Create();
  FreshAnswer := TNNetVolume.Create();
  Fit := TNeuralImageFit.Create;   // averages picture, flip and centre crop
  try
    PictureA.RandomizeGaussian();
    PictureB.RandomizeGaussian();
    Fit.ClassifyImage(Net, PictureA, AnswerAfterA);
    Fit.ClassifyImage(Net, PictureB, AnswerAfterA);
    Fit.ClassifyImage(FreshNet, PictureB, FreshAnswer);
    AssertEquals('Answer size', FreshAnswer.Size, AnswerAfterA.Size);
    for I := 0 to FreshAnswer.Size - 1 do
      AssertEquals('The answer for B must not depend on the picture before it',
        FreshAnswer.FData[I], AnswerAfterA.FData[I], 1e-6);
    AssertEquals('The averaged probabilities sum to 1', 1, AnswerAfterA.GetSum(), 1e-5);
  finally
    Fit.Free;
    FreshAnswer.Free;
    AnswerAfterA.Free;
    PictureB.Free;
    PictureA.Free;
    FreshNet.Free;
    Net.Free;
  end;
end;

// GetTrainingProc of each thread over lists of PictureCount pictures whose
// class is their index: every draw lies in the thread's own range, and the
// range's last picture is drawn too (ranges of 1 to 4 pictures).
procedure TTestNeuralFit.TestLoadingFitDrawsOnlyItsOwnRange;
const
  CaseCount = 4;
  PictureCounts: array[0..CaseCount - 1] of integer = (12, 7, 4, 5);
  ThreadCounts: array[0..CaseCount - 1] of integer = (3, 3, 4, 4);
  DrawsPerThread = 200;
var
  Folder: string;
  Picture, PictureInput, PictureOutput: TNNetVolume;
  FileNames: TFileNameList;
  Fit: TImageLoadingFitWithAccess;
  CaseIdx, PictureCount, ThreadId, DrawPos, StartPos, FinishPos, I: integer;
  IsLastDrawn: boolean;
begin
  Folder := GetTempDir(False) + 'testneuralfit-ranges' + PathDelim;
  ForceDirectories(Folder);
  Picture := TNNetVolume.Create(2, 2, 3);
  Picture.Fill(128);
  PictureInput := TNNetVolume.Create();
  PictureOutput := TNNetVolume.Create();
  FileNames := TFileNameList.Create();
  Fit := TImageLoadingFitWithAccess.Create();
  try
    for I := 0 to 11 do
      AssertTrue('Writing a test picture',
        SaveImageFromVolumeIntoFile(Picture, Folder + Format('%.2d.png', [I])));
    Fit.FSizeX := 2;
    Fit.FSizeY := 2;
    Fit.FTrainingFileNames := FileNames;
    RandSeed := 5;
    for CaseIdx := 0 to CaseCount - 1 do
    begin
      PictureCount := PictureCounts[CaseIdx];
      FileNames.Clear;
      for I := 0 to PictureCount - 1 do
        FileNames.AddInteger(Folder + Format('%.2d.png', [I]), I);
      FileNames.ClassCount := PictureCount;
      Fit.FThreadNum := ThreadCounts[CaseIdx];
      Fit.FTrainingSampleProcessedCnt.ReSize(PictureCount);
      Fit.FTrainingSampleProcessedCnt.Fill(0);
      for ThreadId := 0 to Fit.FThreadNum - 1 do
      begin
        TNeuralThreadList.CalculateWorkingRange(ThreadId, Fit.FThreadNum,
          PictureCount, StartPos, FinishPos);
        IsLastDrawn := false;
        for DrawPos := 1 to DrawsPerThread do
        begin
          Fit.GetTrainingProc(DrawPos, ThreadId, PictureInput, PictureOutput);
          AssertTrue(Format('%d pictures, %d threads: thread %d drew picture %d' +
            ' outside its range %d..%d', [PictureCount, Fit.FThreadNum, ThreadId,
            PictureInput.Tag, StartPos, FinishPos]),
            (PictureInput.Tag >= StartPos) and (PictureInput.Tag <= FinishPos));
          if PictureInput.Tag = FinishPos then IsLastDrawn := true;
        end;
        AssertTrue(Format('%d pictures, %d threads: thread %d never drew picture %d',
          [PictureCount, Fit.FThreadNum, ThreadId, FinishPos]), IsLastDrawn);
      end;
    end;
  finally
    Fit.FTrainingFileNames := nil;
    Fit.Free;
    FileNames.Free;
    PictureOutput.Free;
    PictureInput.Free;
    Picture.Free;
    for I := 0 to 11 do DeleteFile(Folder + Format('%.2d.png', [I]));
    RemoveDir(Folder);
  end;
end;

procedure TTestNeuralFit.TestImageLoadingFitDimensions;
var
  Base, PictureFile: string;
  Picture, PictureInput, Target: TNNetVolume;
  FileNames: TFileNameList;
  Fit: TImageLoadingFitWithAccess;
  I: integer;

  procedure ExpectError(LoadPair: TNNetGet2VolumesProc; const Detail: string);
  begin
    try
      LoadPair(0, 0, PictureInput, Target);
    except
      on E: Exception do
      begin
        AssertTrue(E.Message, Pos(ExtractFileName(FileNames[0]), E.Message) > 0);
        AssertTrue(E.Message, Pos(Detail, E.Message) > 0);
        exit;
      end;
    end;
    Fail('Expected an image error containing ' + Detail);
  end;

  procedure CheckPicture(LoadPair: TNNetGet2VolumesProc);
  var
    SamplePos: integer;
  begin
    PictureInput.ReSize(2, 3, 3);
    LoadPair(0, 0, PictureInput, Target);
    AssertEquals('Width', 3, PictureInput.SizeX);
    AssertEquals('Height', 2, PictureInput.SizeY);
    AssertEquals('RGB', 3, PictureInput.Depth);
    for SamplePos := 0 to Picture.Size - 1 do
      AssertEquals('RGB sample ' + IntToStr(SamplePos), Picture.Raw[SamplePos] / 64 - 2,
        PictureInput.Raw[SamplePos], 0);
    AssertEquals('Image class', 1, PictureInput.Tag);
    AssertEquals('Target class', 1, Target.Tag);
    AssertEquals('Class count', 2, Target.Size);
    AssertEquals('Other class', 0, Target.Raw[0], 0);
    AssertEquals('True class', 1, Target.Raw[1], 0);
  end;

begin
  Base := GetTempFileName(GetTempDir(false), 'fit-dimensions-' + IntToStr(System.GetProcessID) + '-');
  PictureFile := Base + '.png';
  Picture := TNNetVolume.Create(3, 2, 3);
  PictureInput := TNNetVolume.Create();
  Target := TNNetVolume.Create();
  FileNames := TFileNameList.Create();
  Fit := TImageLoadingFitWithAccess.Create();
  try
    for I := 0 to Picture.Size - 1 do Picture.Raw[I] := I * 15;
    AssertTrue('Write rectangular PNG', SaveImageFromVolumeIntoFile(Picture, PictureFile));
    FileNames.AddInteger(PictureFile, 1);
    FileNames.ClassCount := 2;
    Fit.FTrainingFileNames := FileNames;
    Fit.FValidationFileNames := FileNames;
    Fit.FTestFileNames := FileNames;
    Fit.FThreadNum := 1;
    Fit.FTrainingSampleProcessedCnt.ReSize(1);
    AssertFalse('Resizing is the default', Fit.StrictImageLoading);
    Fit.FSizeX := 3;
    Fit.FSizeY := 2;
    CheckPicture(@Fit.GetTestProc);
    Fit.FSizeX := 2;
    Fit.FSizeY := 3;
    Fit.GetValidationProc(0, 0, PictureInput, Target);
    AssertEquals('Resized width', 2, PictureInput.SizeX);
    AssertEquals('Resized height', 3, PictureInput.SizeY);
    AssertEquals('Resized class', 1, PictureInput.Tag);
    Fit.StrictImageLoading := true;
    ExpectError(@Fit.GetTrainingProc, '3x2 pixels. Expected 2x3');
    Fit.FSizeX := 3;
    ExpectError(@Fit.GetValidationProc, '3x2 pixels. Expected 3x3');
    Fit.FSizeX := 2;
    Fit.FSizeY := 2;
    ExpectError(@Fit.GetTestProc, '3x2 pixels. Expected 2x2');
    Fit.FSizeX := 3;
    AssertEquals('Fit width', 3, Fit.SizeX);
    AssertEquals('Fit height', 2, Fit.SizeY);
    CheckPicture(@Fit.GetTrainingProc);
    CheckPicture(@Fit.GetValidationProc);
    CheckPicture(@Fit.GetTestProc);

    // FPC 3.2 returns false for PNG data with an unknown file extension.
    AssertTrue('Write PNG with .tmp extension', SaveImageFromVolumeIntoPNGFile(Picture, Base));
    if not LoadImageFromFileIntoVolume(Base, PictureInput) then
    begin
      FileNames[0] := Base;
      ExpectError(@Fit.GetTestProc, 'Could not decode');
      FileNames[0] := PictureFile;
    end;

    Fit.TrainingVolumeCacheEnabled := true;
    Fit.TrainingVolumeCachePct := 100;
    Fit.TrainingVolumeCacheSize := 1;
    Fit.FTrainingVolumeCache := TNNetVolumeList.Create();
    Fit.FTrainingVolumeCache.AddVolumes(1, 3, 2, 3);
    Fit.FTrainingVolumeCache.FillTag(0, -1);
    Fit.FSizeY := 4;
    ExpectError(@Fit.GetTrainingProc, '3x2 pixels. Expected 3x4');
    AssertEquals('Rejected image did not enter the cache', -1, Fit.FTrainingVolumeCache[0].Tag);
    Fit.FSizeY := 2;
    CheckPicture(@Fit.GetTrainingProc);
    TFileStream.Create(PictureFile, fmCreate).Free;
    CheckPicture(@Fit.GetTrainingProc);
    ExpectError(@Fit.GetValidationProc, 'Could not decode');
  finally
    Fit.FTrainingVolumeCache.Free;
    Fit.Free;
    FileNames.Free;
    Target.Free;
    PictureInput.Free;
    Picture.Free;
    DeleteFile(PictureFile);
    DeleteFile(Base);
  end;
end;

procedure TTestNeuralFit.TestImageLoadingFitWorkerFailure;
var
  Base, GoodFile, BadFile: string;
  GoodFileReader: TFileStream;
  Picture: TNNetVolume;
  Training, HeldOut, TestFiles: TFileNameList;
  Net: TNNet;
  Fit: TImageLoadingFitWithAccess;

  procedure RunFit(ExpectFailure: boolean);
  var
    Failure: string;
  begin
    Failure := '';
    try
      Fit.FitLoading(Net, 3, 2, Training, HeldOut, TestFiles, 2, 1);
    except
      on E: Exception do Failure := E.Message;
    end;
    if ExpectFailure then
    begin
      AssertTrue('Worker must identify the corrupt PNG: ' + Failure,
        Pos(ExtractFileName(BadFile), Failure) > 0);
      AssertTrue(Failure, Pos('Could not decode', Failure) > 0);
    end
    else AssertEquals('Retry after worker errors', '', Failure);
    AssertFalse('Workers must stop', Fit.Running);
    AssertFalse('Fit must release the cache', Assigned(Fit.FTrainingVolumeCache));
  end;

begin
  Base := GetTempFileName(GetTempDir(false), 'fit-worker-' + IntToStr(System.GetProcessID) + '-');
  GoodFile := Base + '.png';
  BadFile := Base + '-corrupt.png';
  Picture := TNNetVolume.Create(3, 2, 3);
  Training := TFileNameList.Create();
  HeldOut := TFileNameList.Create();
  TestFiles := TFileNameList.Create();
  Net := TNNet.Create();
  Fit := TImageLoadingFitWithAccess.Create();
  try
    AssertTrue('Write PNG', SaveImageFromVolumeIntoFile(Picture, GoodFile));
    TFileStream.Create(BadFile, fmCreate).Free;
    Training.ClassCount := 2;
    Training.AddInteger(GoodFile, 0);
    Training.AddInteger(BadFile, 1);
    HeldOut.ClassCount := 2;
    HeldOut.AddInteger(BadFile, 1);
    Net.AddLayer([TNNetInput.Create(3, 2, 3), TNNetFullConnectLinear.Create(2),
      TNNetSoftMax.Create()]);
    Fit.HideMessages();
    Fit.Verbose := false;
    Fit.FileNameBase := Base;
    Fit.MaxThreadNum := 2;
    Fit.FDefaultThreadCount := 2;
    Fit.StrictImageLoading := true;
    Fit.HasResizing := false;
    Fit.MaxCropSize := 0;
    RunFit(true);
    Training[1] := GoodFile;
    Fit.TrainingVolumeCacheEnabled := true;
    Fit.TrainingVolumeCacheSize := 1;
    // Keep a reader open so the test covers overlapping reads on every run.
    GoodFileReader := TFileStream.Create(GoodFile, fmOpenRead or fmShareDenyWrite);
    try
      RunFit(true);
      HeldOut[0] := GoodFile;
      RunFit(false);
    finally
      GoodFileReader.Free;
    end;
  finally
    Fit.Free;
    Net.Free;
    TestFiles.Free;
    HeldOut.Free;
    Training.Free;
    Picture.Free;
    DeleteFile(BadFile);
    DeleteFile(GoodFile);
    DeleteFile(Base + '.nn');
    DeleteFile(Base + '.csv');
    DeleteFile(Base);
  end;
end;

procedure TWorkerDataSource.GetTrainingPair(Idx, ThreadId: integer; vInput,
  vOutput: TNNetVolume);
begin
  if (ThreadId = FailingThread) and not IsFailingInHeldOut then
    raise EWorkerFailure.CreateFmt('training worker %d failed', [ThreadId]);
  vInput.ReSize(1, 1, 1);
  vOutput.ReSize(1, 1, 1);
  vInput.Raw[0] := 0.5;
  vOutput.Raw[0] := 0.25;
end;

procedure TWorkerDataSource.GetHeldOutPair(Idx, ThreadId: integer; vInput,
  vOutput: TNNetVolume);
begin
  if (ThreadId = FailingThread) and IsFailingInHeldOut then
    raise EWorkerFailure.CreateFmt('held-out worker %d failed', [ThreadId]);
  if Idx < Length(HeldOutCalls) then InterLockedIncrement(HeldOutCalls[Idx]);
  vInput.ReSize(1, 1, 1);
  vOutput.ReSize(1, 1, 1);
  vInput.Raw[0] := 0.5;
  vOutput.Raw[0] := Idx;
end;

// A hit for an even picture index (the expected value is the index).
function EvenPictureHit(A, B: TNNetVolume; ThreadId: integer): boolean;
begin
  Result := Round(A.Raw[0]) mod 2 = 0;
end;

procedure TFitLoadingRunner.Execute;
begin
  ErrorClass := nil;
  try
    Fit.FitLoading(Net, 16, 8, 0, 4, 2, @Source.GetTrainingPair,
      @Source.GetHeldOutPair, nil);
  except
    on E: Exception do
    begin
      ErrorClass := E.ClassType;
      ErrorMessage := E.Message;
    end;
  end;
end;

// 4 threads, thread 1 raises in training (the others wait for it in
// ReduceThreadDeltas) or in the held-out pass: FitLoading ends with its error.
procedure TTestNeuralFit.TestFailingWorkerEndsTheFit;
const
  WaitLimitMs = 10000;
var
  Net: TNNet;
  Fit: TNeuralFitWithAccess;
  Source: TWorkerDataSource;
  Runner: TFitLoadingRunner;
  Base, ExpectedMessage: string;
  StartTick: QWord;
  IsHung: boolean;
  CaseIdx: integer;
begin
  Base := GetTempDir(False) + 'testneuralfit-worker-failure';
  for CaseIdx := 0 to 1 do
  begin
    Net := TNNet.Create();
    Net.AddLayer([TNNetInput.Create(1), TNNetFullConnectLinear.Create(1)]);
    Fit := TNeuralFitWithAccess.Create;
    Source := TWorkerDataSource.Create;
    Runner := TFitLoadingRunner.Create(true);
    try
      Fit.HideMessages;
      Fit.Verbose := False;
      // zwj: independent file name per case. Case 0's FitLoading exception can
      // skip CloseFile(CSVFile) (the library's handle leak), and reusing the
      // same base makes case 1's ReWrite fail with EInOutError "Access denied"
      // on Windows before the worker error surfaces.
      Fit.FileNameBase := Base + IntToStr(CaseIdx);
      Fit.MaxThreadNum := 4;
      Fit.FDefaultThreadCount := 4;
      Fit.InferHitFn := @EvenPictureHit;
      Source.FailingThread := 1;
      Source.IsFailingInHeldOut := CaseIdx = 1;
      if Source.IsFailingInHeldOut
        then ExpectedMessage := 'held-out worker 1 failed'
        else ExpectedMessage := 'training worker 1 failed';
      Runner.Fit := Fit;
      Runner.Net := Net;
      Runner.Source := Source;
      Runner.Start;
      StartTick := GetTickCount64();
      while not Runner.Finished and (GetTickCount64() - StartTick < WaitLimitMs) do
        Sleep(5);
      IsHung := not Runner.Finished;
      // The escape a caller has today: the waiting workers poll ShouldQuit.
      if IsHung then Fit.ShouldQuit := true;
      Runner.WaitFor;
      AssertFalse(ExpectedMessage + ': FitLoading still ran after ' +
        IntToStr(WaitLimitMs) + ' ms', IsHung);
      AssertTrue(ExpectedMessage + ': FitLoading must raise the worker''s error',
        Runner.ErrorClass = EWorkerFailure);
      AssertEquals('The worker''s message', ExpectedMessage, Runner.ErrorMessage);
      AssertFalse(ExpectedMessage + ': ShouldQuit must be as before the batch',
        Fit.ShouldQuit);
      if not Source.IsFailingInHeldOut then
        AssertEquals(ExpectedMessage + ': the failed batch must leave no deltas',
          0, Net.GetLastLayer.Neurons[0].Delta.GetSumAbs(), 0);
    finally
      Runner.Free;
      if Fit.Running then Fit.FreeMemory();
      Fit.Free;
      Source.Free;
      Net.Free;
      DeleteFile(Base + '.nn');
      DeleteFile(Base + '.csv');
    end;
  end;
end;

// The held-out pass over N pictures with T threads asks for each picture once
// and counts N, so the accuracy is hits / N (even indices hit).
procedure TTestNeuralFit.TestHeldOutPassCountsEveryPicture;
const
  CaseCount = 7;
  PictureCounts: array[0..CaseCount - 1] of integer = (8, 10, 5, 3, 7, 1, 9);
  ThreadCounts: array[0..CaseCount - 1] of integer = (4, 4, 4, 4, 3, 2, 1);
var
  Net: TNNet;
  Fit: TNeuralFitWithAccess;
  Source: TWorkerDataSource;
  CaseIdx, PictureCount, I: integer;
  CaseText: string;
begin
  for CaseIdx := 0 to CaseCount - 1 do
  begin
    PictureCount := PictureCounts[CaseIdx];
    CaseText := Format('%d pictures, %d threads', [PictureCount,
      ThreadCounts[CaseIdx]]);
    Net := TNNet.Create();
    Net.AddLayer([TNNetInput.Create(1), TNNetFullConnectLinear.Create(1)]);
    Fit := TNeuralFitWithAccess.Create;
    Source := TWorkerDataSource.Create;
    try
      Fit.HideMessages;
      Fit.Verbose := False;
      Fit.MaxThreadNum := ThreadCounts[CaseIdx];
      Fit.FDefaultThreadCount := ThreadCounts[CaseIdx];
      Fit.InferHitFn := @EvenPictureHit;
      Source.FailingThread := -1;
      SetLength(Source.HeldOutCalls, PictureCount);
      Fit.AllocateMemory(Net, ThreadCounts[CaseIdx], @Source.GetTrainingPair,
        @Source.GetHeldOutPair, nil);
      AssertEquals(CaseText + ': threads', ThreadCounts[CaseIdx], Fit.FThreadNum);
      Fit.RunValidationBatch(PictureCount);
      for I := 0 to PictureCount - 1 do
        AssertEquals(CaseText + ': picture ' + IntToStr(I) + ' asked for', 1,
          Source.HeldOutCalls[I]);
      AssertEquals(CaseText + ': pictures counted', PictureCount,
        Fit.FGlobalHit + Fit.FGlobalMiss);
      AssertEquals(CaseText + ': hits', (PictureCount + 1) div 2, Fit.FGlobalHit);
    finally
      if Fit.Running then Fit.FreeMemory();
      Fit.Free;
      Source.Free;
      Net.Free;
    end;
  end;
end;

// TNeuralImageFit's held-out pass over N pictures with T thread blocks (run
// one after the other): each block counts its pictures, all of them N.
procedure TTestNeuralFit.TestImageFitHeldOutPassCountsEveryPicture;
const
  CaseCount = 7;
  PictureCounts: array[0..CaseCount - 1] of integer = (8, 10, 5, 3, 7, 1, 9);
  ThreadCounts: array[0..CaseCount - 1] of integer = (4, 4, 4, 4, 3, 2, 1);
var
  Net: TNNet;
  Fit: TImageFitWithAccess;
  Pictures: TNNetVolumeList;
  Picture: TNNetVolume;
  CaseIdx, PictureCount, ThreadCount, ThreadIdx, I, BlockStart, BlockEnd: integer;
  CaseText: string;
begin
  for CaseIdx := 0 to CaseCount - 1 do
  begin
    PictureCount := PictureCounts[CaseIdx];
    ThreadCount := ThreadCounts[CaseIdx];
    CaseText := Format('%d pictures, %d threads', [PictureCount, ThreadCount]);
    RandSeed := 12;
    Net := TNNet.Create();
    Net.AddLayer([TNNetInput.Create(2, 2, 1), TNNetFullConnectLinear.Create(2),
      TNNetSoftMax.Create()]);
    Pictures := TNNetVolumeList.Create();
    Fit := TImageFitWithAccess.Create;
    try
      for I := 0 to PictureCount - 1 do
      begin
        Picture := TNNetVolume.Create(2, 2, 1);
        Picture.RandomizeGaussian();
        Picture.Tag := I mod 2;
        Pictures.Add(Picture);
      end;
      Fit.MultipleSamplesAtValidation := False;
      Fit.FNumClasses := 2;
      Fit.FThreadNum := ThreadCount;
      Fit.FWorkingVolumes := Pictures;
      Fit.FThreadNN := TNNetDataParallelism.Create(Net, ThreadCount);
      Fit.FAvgWeight := Net.Clone();
      for ThreadIdx := 0 to ThreadCount - 1 do
      begin
        BlockStart := Fit.FGlobalHit + Fit.FGlobalMiss;
        Fit.TestNNThread(ThreadIdx, ThreadCount);
        BlockEnd := Fit.FGlobalHit + Fit.FGlobalMiss;
        if ThreadIdx < ThreadCount - 1 then
          AssertEquals(CaseText + ': block of thread ' + IntToStr(ThreadIdx),
            PictureCount div ThreadCount, BlockEnd - BlockStart);
      end;
      AssertEquals(CaseText + ': pictures counted', PictureCount,
        Fit.FGlobalHit + Fit.FGlobalMiss);
    finally
      Fit.FWorkingVolumes := nil;
      FreeAndNil(Fit.FThreadNN);
      FreeAndNil(Fit.FAvgWeight);
      Fit.Free;
      Pictures.Free;
      Net.Free;
    end;
  end;
end;

// Checks that Net.Layers[1], a TNNetActNorm, is initialised and that a forward
// on a new input leaves its weights as they are.
procedure CheckActNormIsInitialised(Test: TTestCase; const Route: string; Net: TNNet);
var
  ActNorm: TNNetActNorm;
  NewInput, LogScale, Bias: TNNetVolume;
  ElementPos: integer;
begin
  ActNorm := TNNetActNorm(Net.Layers[1]);
  NewInput := TNNetVolume.Create();
  LogScale := TNNetVolume.Create();
  Bias := TNNetVolume.Create();
  try
    Test.AssertTrue(Route + ': the initialised flag must be set',
      ActNorm.Initialised);
    LogScale.Copy(ActNorm.Neurons[0].Weights);
    Bias.Copy(ActNorm.Neurons[1].Weights);
    NewInput.ReSize(Net.Layers[0].Output);
    for ElementPos := 0 to NewInput.Size - 1 do
      NewInput.Raw[ElementPos] := Cos(ElementPos * 1.3) * 2 - 0.5;
    Net.Compute(NewInput);
    Test.AssertEquals(Route + ': logs changed by a forward, sum |diff|', 0,
      LogScale.SumDiff(ActNorm.Neurons[0].Weights), 0);
    Test.AssertEquals(Route + ': b changed by a forward, sum |diff|', 0,
      Bias.SumDiff(ActNorm.Neurons[1].Weights), 0);
  finally
    Bias.Free;
    LogScale.Free;
    NewInput.Free;
  end;
end;

function BuildActNormFitNet(): TNNet;
begin
  Result := TNNet.Create();
  Result.AddLayer([TNNetInput.Create(4, 1, 4), TNNetActNorm.Create(false),
    TNNetFullConnectLinear.Create(2)]);
end;

// PairCount pairs; each input is the first one scaled by 1 + PairPos * ScaleStep.
function BuildActNormFitPairs(PairCount: integer;
  ScaleStep: TNeuralFloat): TNNetVolumePairList;
var
  PairPos, ElementPos: integer;
  Pair: TNNetVolumePair;
begin
  Result := TNNetVolumePairList.Create();
  for PairPos := 0 to PairCount - 1 do
  begin
    Pair := TNNetVolumePair.Create();
    Pair.A.ReSize(4, 1, 4);
    Pair.B.ReSize(2, 1, 1);
    for ElementPos := 0 to Pair.A.Size - 1 do
      Pair.A.Raw[ElementPos] :=
        (Sin(ElementPos * 0.6) * 0.7 + 0.2) * (1 + PairPos * ScaleStep);
    Pair.B.Fill(0.3);
    Result.Add(Pair);
  end;
end;

procedure TTestNeuralFit.TestFitKeepsActNormWeights;
var
  Net, Saved: TNNet;
  Fit: TNeuralFit;
  Pairs: TNNetVolumePairList;
  Base: string;
begin
  Base := GetTempDir(False) + 'testneuralfit-actnorm';
  DeleteFile(Base + '.nn');
  Net := BuildActNormFitNet();
  Saved := TNNet.Create();
  Pairs := BuildActNormFitPairs(4, 0.1);
  Fit := TNeuralFit.Create;
  try
    Fit.HideMessages;
    Fit.Verbose := False;
    Fit.MaxThreadNum := 2;
    Fit.FileNameBase := Base;
    Fit.InitialLearningRate := 0.001;
    Fit.TargetAccuracy := 2;
    Fit.LoadBestAtEnd := False;
    Fit.InferHitFn := @QuitTestHit;
    GQuitTestHits := True; // every answer is a hit, so epoch 1 saves the file
    Fit.Fit(Net, Pairs, Pairs, nil, 2, 1);
    AssertTrue('Fit must save the best-result file', FileExists(Base + '.nn'));
    Saved.LoadFromFile(Base + '.nn');
    CheckActNormIsInitialised(Self, 'net after Fit', Net);
    CheckActNormIsInitialised(Self, 'net loaded from the file of Fit', Saved);
  finally
    Fit.Free;
    Pairs.Free;
    Saved.Free;
    Net.Free;
    DeleteFile(Base + '.nn');
    DeleteFile(Base + '.csv');
  end;
end;

procedure TTestNeuralFit.TestImageFitKeepsActNormWeights;
var
  Net, Saved: TNNet;
  Fit: TNeuralImageFit;
  Training: TNNetVolumeList;
  Picture: TNNetVolume;
  PicturePos: integer;
  Base: string;
begin
  Base := GetTempDir(False) + 'testneuralfit-image-actnorm';
  DeleteFile(Base + '.nn');
  RandSeed := 77;
  Net := TNNet.Create();
  Net.AddLayer([TNNetInput.Create(8, 8, 3), TNNetActNorm.Create(false),
    TNNetFullConnectLinear.Create(2), TNNetSoftMax.Create()]);
  Saved := TNNet.Create();
  Training := TNNetVolumeList.Create();
  for PicturePos := 0 to 3 do
  begin
    Picture := TNNetVolume.Create(8, 8, 3);
    Picture.RandomizeGaussian();
    Picture.Tag := PicturePos mod 2;
    Training.Add(Picture);
  end;
  Fit := TNeuralImageFit.Create;
  try
    Fit.HideMessages;
    Fit.Verbose := False;
    Fit.MaxThreadNum := 2;
    Fit.FileNameBase := Base;
    Fit.InitialLearningRate := 0.001;
    Fit.HasResizing := False; // the default crop can leave nothing of 8x8
    Fit.LoadBestAtEnd := False;
    Fit.Fit(Net, Training, nil, nil, 2, 2, 1);
    AssertTrue('Fit must save a file', FileExists(Base + '.nn'));
    Saved.LoadFromFile(Base + '.nn');
    CheckActNormIsInitialised(Self, 'net after the image Fit', Net);
    CheckActNormIsInitialised(Self, 'net loaded from the file of the image Fit', Saved);
  finally
    Fit.Free;
    Training.Free;
    Saved.Free;
    Net.Free;
    DeleteFile(Base + '.nn');
    DeleteFile(Base + '.csv');
  end;
end;

// Learning rate 0 and equal samples: every worker derives the same init, no
// step changes it, so the trained net must hold exactly that init.
procedure TTestNeuralFit.TestFitKeepsActNormDataDependentInit;
var
  Net, Reference: TNNet;
  Fit: TNeuralFit;
  Pairs: TNNetVolumePairList;
  NeuronPos: integer;
  Base: string;
begin
  Base := GetTempDir(False) + 'testneuralfit-actnorm-init';
  Net := BuildActNormFitNet();
  Reference := BuildActNormFitNet();
  Pairs := BuildActNormFitPairs(4, 0);
  Fit := TNeuralFit.Create;
  try
    Fit.HideMessages;
    Fit.Verbose := False;
    Fit.MaxThreadNum := 2;
    Fit.FileNameBase := Base;
    Fit.InitialLearningRate := 0;
    Fit.LearningRateDecay := 0;
    Fit.L2Decay := 0;
    Fit.LoadBestAtEnd := False;
    Fit.Fit(Net, Pairs, nil, nil, 2, 1);
    Reference.Compute(Pairs[0].A);
    for NeuronPos := 0 to 1 do
      AssertEquals('ActNorm neuron ' + IntToStr(NeuronPos) +
        ' after Fit against the init of the sample, sum |diff|', 0,
        Reference.Layers[1].Neurons[NeuronPos].Weights.SumDiff(
          Net.Layers[1].Neurons[NeuronPos].Weights), 1e-6);
  finally
    Fit.Free;
    Pairs.Free;
    Reference.Free;
    Net.Free;
    DeleteFile(Base + '.nn');
    DeleteFile(Base + '.csv');
  end;
end;

// Output and targets are 0 in every sample, so the log-det term would be the
// only gradient that reaches logs: with weight 0, logs keeps its init.
procedure TTestNeuralFit.TestFitUsesActNormLogDetLossWeight;
var
  Net, Reference, Saved: TNNet;
  Fit: TNeuralFit;
  Pairs: TNNetVolumePairList;
  PairPos: integer;
  Base: string;
begin
  Base := GetTempDir(False) + 'testneuralfit-actnorm-logdet';
  DeleteFile(Base + '.nn');
  Net := BuildActNormFitNet();
  TNNetActNorm(Net.Layers[1]).LogDetLossWeight := 0;
  Net.Layers[2].MulWeights(0);
  Reference := BuildActNormFitNet();
  Saved := TNNet.Create();
  Pairs := BuildActNormFitPairs(4, 0);
  for PairPos := 0 to Pairs.Count - 1 do Pairs[PairPos].B.Fill(0);
  Fit := TNeuralFit.Create;
  try
    Fit.HideMessages;
    Fit.Verbose := False;
    Fit.MaxThreadNum := 2;
    Fit.FileNameBase := Base;
    Fit.InitialLearningRate := 0.01;
    Fit.L2Decay := 0;
    Fit.MinBackpropagationError := -1; // Fit skips samples with error 0 otherwise
    Fit.TargetAccuracy := 2;
    Fit.LoadBestAtEnd := False;
    Fit.InferHitFn := @QuitTestHit;
    GQuitTestHits := True; // every answer is a hit, so epoch 1 saves the file
    Fit.Fit(Net, Pairs, Pairs, nil, 2, 1);
    Reference.Compute(Pairs[0].A);
    AssertEquals('logs after Fit against the init of the sample, sum |diff|', 0,
      Reference.Layers[1].Neurons[0].Weights.SumDiff(
        Net.Layers[1].Neurons[0].Weights), 1e-6);
    AssertTrue('Fit must save the best-result file', FileExists(Base + '.nn'));
    Saved.LoadFromFile(Base + '.nn');
    AssertEquals('LogDetLossWeight of the net after Fit', 0,
      TNNetActNorm(Net.Layers[1]).LogDetLossWeight, 0);
    AssertEquals('LogDetLossWeight in the file of Fit', 0,
      TNNetActNorm(Saved.Layers[1]).LogDetLossWeight, 0);
  finally
    Fit.Free;
    Pairs.Free;
    Saved.Free;
    Reference.Free;
    Net.Free;
    DeleteFile(Base + '.nn');
    DeleteFile(Base + '.csv');
  end;
end;

initialization
  RegisterTest(TTestNeuralFit);

end.
