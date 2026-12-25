(*
neuralfit
Copyright (C) 2024 Joao Paulo Schwarz Schuler

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License along
with this program; if not, write to the Free Software Foundation, Inc.,
51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
*)
unit neuralfit;

{$include neuralnetwork.inc}

{$IFDEF FPC}
{$H+}
{$ENDIF}

interface

uses
  Classes, SysUtils, neuralnetwork, neuralvolume, neuralthread, neuraldatasets,
  neuralscheduler, pascoremath32
  {$IFDEF OpenCL}, cl
  {$IFNDEF FPC}, neuralopencl {$ENDIF}
  {$ENDIF}
  {$IFNDEF FPC}, Windows {$ENDIF}
  ;

type
  TNeuralFitBase = class;
  TNeuralFitCallback = class;

  // Abstract base class for training-loop callbacks (a port of the
  // HuggingFace transformers TrainerCallback concept). A callback is an
  // object whose virtual hook methods are invoked by the fit loop at well
  // defined points. All hooks are no-ops by default, so a subclass overrides
  // only the events it cares about. Callbacks are registered on a
  // TNeuralFitBase via AddCallback; the fit object does NOT own them by
  // default (the caller is responsible for freeing them) - see
  // TNeuralFitBase.OwnsCallbacks. Sender is the originating TNeuralFitBase so
  // a callback can read live training state (CurrentEpoch, ValidationLoss,
  // TrainingAccuracy, etc.) and, if needed, request an early stop by setting
  // Sender.ShouldQuit := true.
  // Coded by Claude (AI).
  TNeuralFitCallback = class(TObject)
    public
      // Fired at the start of every epoch, BEFORE any training batch of that
      // epoch runs. Epoch is the 0-based epoch index about to be trained.
      procedure OnEpochBegin(Sender: TNeuralFitBase; Epoch: integer); virtual;
      // Fired at the end of every epoch, AFTER validation/test for that epoch.
      // Epoch is the 1-based count of epochs completed (matches CurrentEpoch).
      procedure OnEpochEnd(Sender: TNeuralFitBase; Epoch: integer); virtual;
      // Fired after every completed training step (optimizer cadence batch).
      // GlobalStep is the running step count (matches CurrentStep).
      procedure OnStepEnd(Sender: TNeuralFitBase; GlobalStep: integer); virtual;
      // Fired once per epoch right after validation metrics are computed.
      // ValLoss/ValAcc are the just-measured validation loss and accuracy
      // (accuracy as a 0..1 rate, same convention as ValidationAccuracy).
      procedure OnEvaluate(Sender: TNeuralFitBase; Epoch: integer;
        ValLoss, ValAcc: TNeuralFloat); virtual;
  end;

  // Early-stopping callback (transformers EarlyStoppingCallback port). Monitors
  // the validation loss reported at OnEvaluate; if it fails to improve by at
  // least MinDelta for Patience consecutive evaluations, it requests an early
  // abort by setting Sender.ShouldQuit := true. With Patience = 0 it never
  // stops. Default MinDelta = 0 (any non-improvement counts). Lower-is-better
  // (validation loss) semantics.
  // Coded by Claude (AI).
  TNeuralFitEarlyStopping = class(TNeuralFitCallback)
    private
      FPatience: integer;
      FMinDelta: TNeuralFloat;
      FBestLoss: TNeuralFloat;
      FWaitCount: integer;
      FHasBest: boolean;
      FStopped: boolean;
    public
      constructor Create(pPatience: integer = 1; pMinDelta: TNeuralFloat = 0.0);
      // Resets the internal best/wait state so the callback can be reused for a
      // fresh fit. Called automatically nowhere - call it before re-fitting.
      procedure Reset();
      procedure OnEvaluate(Sender: TNeuralFitBase; Epoch: integer;
        ValLoss, ValAcc: TNeuralFloat); override;
      property Patience: integer read FPatience write FPatience;
      property MinDelta: TNeuralFloat read FMinDelta write FMinDelta;
      // True once the callback has fired a stop request.
      property Stopped: boolean read FStopped;
      // Best (lowest) validation loss seen so far.
      property BestLoss: TNeuralFloat read FBestLoss;
    end;

  // Stochastic Weight Averaging callback (a port of torch.optim.swa_utils).
  // Maintains an EQUAL-WEIGHT running mean of the live network weights,
  // snapshotting at the end of every epoch in the averaging window (epochs
  // >= StartEpoch, every SnapshotEveryEpochs-th epoch). Unlike the EMA wiring
  // (TNeuralFitBase.EnableEMA, a decayed running average), SWA is a plain mean
  // of K snapshots over the schedule tail. The averaging math is delegated to
  // TNNetSWAWrapper (neuralnetwork.pas) - it is NOT reimplemented here.
  //
  // Implemented as a CALLBACK (rather than as TNeuralFitBase fields like EMA)
  // because the new callback API already exposes exactly the hook SWA needs -
  // OnEpochEnd - so no growth of TNeuralFitBase is required; the wrapper, the
  // live-weight stash and the swap state all live on the callback. The
  // store/load/restore swap mirrors the EMA Apply/Restore plumbing
  // (TNeuralFitBase.ApplyEMAWeights / RestoreLiveWeights): ApplySWAWeights
  // stashes the live weights then copies the averaged shadow into the net so
  // the caller can eval/save; RestoreLiveWeights puts the live weights back so
  // training continues bit-identically.
  //
  // SWA constant/cyclic LR phase: the torch SWALR schedule (holding a constant
  // SWA learning rate, or cycling it, during the averaging tail) is a learning
  // -rate concern, not an averaging concern. It is supplied independently via
  // the existing LR machinery (e.g. Fit.CyclicalLearningRateLen for a cyclic
  // tail, or a custom/constant InitialLearningRate), so this callback does NOT
  // touch the learning rate - it only accumulates and swaps weights.
  //
  // BatchNorm running-stats recompute (torch's update_bn): SKIPPED here. This
  // library's normalization layers (TNNetLayerNorm / TNNetRMSNorm / TNNetGroupNorm)
  // compute their statistics per-forward-pass from the current activations and
  // carry NO persistent running mean/var that an averaged-weight forward pass
  // would invalidate, so no BN-recompute pass is needed. If a running-stats BN
  // layer is added later, a post-SWA recompute pass over the training data
  // would have to be layered on.
  // Coded by Claude (AI).
  TNeuralFitSWA = class(TNeuralFitCallback)
    private
      FStartEpoch: integer;          // first (1-based) epoch to snapshot
      FSnapshotEveryEpochs: integer; // snapshot cadence within the window
      FSWA: TNNetSWAWrapper;         // averaging machinery (owned, lazy)
      FSaved: TNNet;                 // live weights stashed during a swap (owned)
      FSwapped: boolean;             // true while averaged weights are swapped in
      FLastNN: TNNet;                // net the wrapper was created against
    public
      // pStartEpoch         = first 1-based epoch whose end-of-epoch weights are
      //                       folded into the average (epochs before it are
      //                       ignored). Defaults to 1 (average the whole run).
      // pSnapshotEveryEpochs= snapshot cadence within the window (>=1). 1 means
      //                       every epoch; 2 means every other epoch, etc.
      constructor Create(pStartEpoch: integer = 1;
        pSnapshotEveryEpochs: integer = 1);
      destructor Destroy(); override;
      // Resets the running mean (and any active swap) so the callback can be
      // reused for a fresh fit.
      procedure Reset();
      // Folds the current live weights of Sender.NN into the running mean when
      // the epoch is in the averaging window. Called automatically by the fit
      // loop at the end of each epoch.
      procedure OnEpochEnd(Sender: TNeuralFitBase; Epoch: integer); override;
      // Swaps the averaged (SWA) weights INTO the live net for eval/save,
      // stashing the live training weights so they can be restored. No-op
      // (returns false) when no snapshot has been accumulated yet, or when a
      // swap is already active. Pairs with RestoreLiveWeights.
      function ApplySWAWeights(pNN: TNNet): boolean;
      // Restores the live training weights stashed by ApplySWAWeights, leaving
      // them bit-identical to before the swap. No-op if no swap is active.
      procedure RestoreLiveWeights(pNN: TNNet);
      // The shadow network holding the averaged weights (nil until the first
      // snapshot; owned by the wrapper). Read-only convenience accessor.
      function SWAShadowNet(): TNNet;
      // Number of snapshots folded into the current average.
      function SnapshotCount(): integer;
      // True while the averaged weights are swapped into the live net.
      property Swapped: boolean read FSwapped;
      property StartEpoch: integer read FStartEpoch write FStartEpoch;
      property SnapshotEveryEpochs: integer read FSnapshotEveryEpochs
        write FSnapshotEveryEpochs;
    end;

  // This is a base class for all optimizers
  TNeuralOptimizer = class(TMObject)
  private
    FNN: TNNet;
    FFit: TNeuralFitBase;
  public
    procedure ReSet(); virtual;
    procedure SetNN(pNN: TNNet; pFit: TNeuralFitBase);
    procedure Optimize(); virtual; abstract;
    procedure ForceDeltaLimists();
  end;

  // SGD optimization method
  TNeuralOptimizerSGD = class(TNeuralOptimizer)
  public
    procedure ReSet(); override;
    procedure Optimize(); override;
  end;

  // Adam optimization method
  TNeuralOptimizerAdam = class(TNeuralOptimizer)
  protected
    FBeta1: TNeuralFloat;
    FBeta2: TNeuralFloat;
    FEpsilon: TNeuralFloat;
    FAdamInitialized: boolean;
  public
    constructor Create(
      Beta1: TNeuralFloat = 0.9;
      Beta2: TNeuralFloat = 0.98;
      Epsilon: TNeuralFloat = 1e-07); reintroduce; overload;

    // Memory Initializer for Adam optimizer
    function InitAdam(Beta1, Beta2, Epsilon: TNeuralFloat): TNNetLayer;

    procedure Optimize(); override;
    procedure ReSet(); override;
  end;

  // AdamW optimization method (Loshchilov & Hutter, "Decoupled Weight Decay
  // Regularization", 2019). Runs exactly the same Adam step as
  // TNeuralOptimizerAdam and then applies the weight decay DIRECTLY to the
  // weights: W := W * (1 - CurrentLearningRate * WeightDecay). The decay
  // term never passes through the Adam moment estimates - that is the
  // difference vs adding an L2 term to the gradient. Biases are never
  // decayed and normalization layers (TNNetLayerNorm, TNNetTokenLayerNorm,
  // TNNetRMSNorm, TNNetGroupNorm, channel normalizations, ...) are skipped;
  // see TNNet.ApplyDecoupledWeightDecay. With WeightDecay = 0 this optimizer
  // behaves exactly like TNeuralOptimizerAdam.
  // Coded by Claude (AI).
  TNeuralOptimizerAdamW = class(TNeuralOptimizerAdam)
  protected
    FWeightDecay: TNeuralFloat;
  public
    constructor Create(
      Beta1: TNeuralFloat = 0.9;
      Beta2: TNeuralFloat = 0.98;
      Epsilon: TNeuralFloat = 1e-07;
      WeightDecay: TNeuralFloat = 0.01); overload;

    procedure Optimize(); override;

    property WeightDecay: TNeuralFloat read FWeightDecay write FWeightDecay;
  end;

  // Lion optimization method (Chen et al., "Symbolic Discovery of Optimization
  // Algorithms", 2023). The update direction is the SIGN of an interpolated
  // momentum:
  //   c_t = beta1 * m_{t-1} + (1 - beta1) * g
  //   W  -= lr * sign(c_t)        ( + decoupled AdamW-style weight decay )
  //   m_t = beta2 * m_{t-1} + (1 - beta2) * g
  // Lion keeps a SINGLE momentum buffer m (half of Adam's optimizer state,
  // which needs both a first and a second moment). Because the step is a pure
  // sign, the per-coordinate update is +-lr before the fit's ClipNorm (default
  // 1.0) or ClipDelta limits the step per layer; Lion therefore usually
  // wants a smaller learning rate and a larger weight decay than Adam.
  // Weight decay is decoupled (applied directly to the weights via
  // TNNet.ApplyDecoupledWeightDecay, so biases and normalization layers are
  // skipped). With WeightDecay = 0 it is plain Lion.
  // Coded by Claude (AI).
  TNeuralOptimizerLion = class(TNeuralOptimizer)
  protected
    FBeta1: TNeuralFloat;
    FBeta2: TNeuralFloat;
    FWeightDecay: TNeuralFloat;
    FInitialized: boolean;
  public
    constructor Create(
      Beta1: TNeuralFloat = 0.9;
      Beta2: TNeuralFloat = 0.99;
      WeightDecay: TNeuralFloat = 0.0); reintroduce; overload;

    procedure Optimize(); override;
    procedure ReSet(); override;

    property WeightDecay: TNeuralFloat read FWeightDecay write FWeightDecay;
  end;

  // Adafactor optimization method (Shazeer & Stern, "Adafactor: Adaptive
  // Learning Rates with Sublinear Memory Cost", 2018). Instead of Adam's full
  // per-element second-moment matrix V (shape R x C), Adafactor stores only a
  // row-moment vector (length R) and a column-moment vector (length C) and
  // reconstructs V on the fly as a rank-1 outer product:
  //   R_t = beta2*R + (1-beta2)*rowmean(g^2 + eps1)
  //   C_t = beta2*C + (1-beta2)*colmean(g^2 + eps1)
  //   Vhat[i,j] = R_t[i]*C_t[j] / mean(R_t)
  //   W -= lr * g / sqrt(Vhat)
  // This is the major memory win: R+C scalars instead of R*C. Non-factorable
  // params (1-D weights, biases) fall back to a full per-element second moment.
  // PRAGMATIC v1 - the following optional Adafactor knobs are DELIBERATELY
  // OMITTED and documented here: (1) the optional first-moment beta1 EMA
  // (this implementation has no momentum on the update direction), and (2) the
  // update RMS clipping (clip-by-RMS of the step); the fit's ClipNorm (default
  // 1.0) or ClipDelta still limits the step per layer. The relative-step learning
  // rate is taken from the host fit's schedule rather than Adafactor's internal
  // rule. The result is a correct, well-documented optimizer that trains.
  // Coded by Claude (AI).
  TNeuralOptimizerAdafactor = class(TNeuralOptimizer)
  protected
    FBeta2: TNeuralFloat;
    FEpsilon: TNeuralFloat;
    FEps1: TNeuralFloat;
    FInitialized: boolean;
  public
    constructor Create(
      Beta2: TNeuralFloat = 0.999;
      Epsilon: TNeuralFloat = 1e-8;
      Eps1: TNeuralFloat = 1e-8); reintroduce; overload;

    procedure Optimize(); override;
    procedure ReSet(); override;
  end;

  // Muon optimization method (Jordan et al. 2024, "Muon: MomentUm Orthogonalized
  // by Newton-schulz", https://kellerjordan.github.io/posts/muon/). For each 2-D
  // weight matrix W (FanOut x FanIn) of a dense layer, per step:
  //   (1) momentum buffer  M <- mu*M + G            (G = accumulated gradient);
  //   (2) ORTHOGONALIZE the update O <- NewtonSchulz5(M) - replace M by the
  //       (approximately) nearest orthogonal matrix using NSIters quintic
  //       Newton-Schulz iterations on the Frobenius-normalized X = M/||M||_F:
  //           X <- a*X + b*(X X^T)X + c*(X X^T)^2 X   (a,b,c)=(3.4445,-4.7750,2.0315)
  //   (3) apply  W <- W - lr*sqrt(max(rows,cols))*O. The sqrt(max(rows,cols))
  //       factor makes the per-element update RMS roughly match Adam's, so the
  //       same learning rate transfers.
  // The 5-step quintic is a DELIBERATELY approximate orthogonalizer (stable
  // fixed points sigma ~ 0.868 and ~1.264, f(1)=0.701): it produces a
  // SEMI-orthogonal update with every singular value squeezed into ~[0.7,1.3],
  // which is all Muon needs to make the update directions near-isotropic.
  // Muon keeps a SINGLE momentum buffer (FBackInertia, like Lion). It applies
  // the orthogonalized step ONLY to genuine 2-D weight matrices (FullConnect /
  // linear layers, where neuron n owns a flat FanIn row); NON-matrix params
  // (biases, and conv kernels whose per-neuron weights are not a flat row) fall
  // back to plain SGD-momentum - mirroring real Muon, which routes vector
  // params to a scalar optimizer (AdamW/SGD). Like the other optimizers here it
  // REQUIRES SetBatchUpdate(True) so Backpropagate accumulates the gradient into
  // Neurons[].Delta (TNeuralFit already sets it).
  // Coded by Claude (AI).
  TNeuralOptimizerMuon = class(TNeuralOptimizer)
  protected
    FMomentum: TNeuralFloat;
    FNSIters: integer;
    FInitialized: boolean;
  public
    constructor Create(
      Momentum: TNeuralFloat = 0.95;
      NSIters: integer = 5); reintroduce; overload;

    procedure Optimize(); override;
    procedure ReSet(); override;

    property Momentum: TNeuralFloat read FMomentum write FMomentum;
    property NSIters: integer read FNSIters write FNSIters;
  end;

  TCustomLearningRateScheduleFn = function(Epoch: integer): single;
  TCustomLearningRateScheduleObjFn = function(Epoch: integer): single of object;

  {$IFNDEF HASTHREADS}
  TMultiThreadProcItem = TObject;
  {$ENDIF}

  TNeuralSaveBest = (SaveBestAccuracy, SaveBestLoss);

  // Edits pOutputError in place; it arrives as pFoundOutput - pExpectedOutput
  // and goes to the last layer as described at TNNet.BackpropagateFromOutputError.
  TNNetOutputErrorFn = procedure(pInput, pExpectedOutput, pFoundOutput,
    pOutputError: TNNetVolume; ThreadId: integer) of object;

  /// This is a base class. Do not use it directly.
  TNeuralFitBase = class(TMObject)
    protected
      FBatchSize: integer;
      FMaxThreadNum, FDefaultThreadCount, FThreadNum: integer;
      FThreadNN: TNNetDataParallelism;
      FAvgWeights: TNNetDataParallelism;
      FAvgWeight: TNNet;
      FAvgWeightEpochCount: integer;
      FCurrentEpoch: integer;
      FCurrentStep: integer;
      FCurrentTrainingError: TNeuralFloat;
      FCustomLearningRateScheduleFn: TCustomLearningRateScheduleFn;
      FCustomLearningRateScheduleObjFn: TCustomLearningRateScheduleObjFn;
      FDataAugmentation: boolean;
      // Per-thread "my subtree of deltas is merged" publication, one slot per
      // worker. It is written by one thread and read by another with no lock
      // around it, so it MUST be an atomic word: NeuralAtomicIncrement's full
      // barrier is what orders a worker's delta writes ahead of the flag its
      // partner spins on, and NeuralAtomicRead is the matching acquire.
      FFinishedThread: array of LongInt;
      {$IFDEF HASTHREADS}FCritSec: TRTLCriticalSection;{$ENDIF}
      FNN: TNNet;
      FGlobalHit: integer;
      FGlobalMiss: integer;
      FGlobalTotal: integer;
      FGlobalTotalLoss: single;
      FGlobalErrorSum: single;
      FInertia: single;
      FStaircaseEpochs: integer;
      FStepSize: integer;
      FMaxEpochs: integer;
      FMultipleSamplesAtValidation: boolean;
      FVerbose: boolean;
      FLearningRateDecay: single;
      FInitialLearningRate: single;
      FCyclicalLearningRateLen: integer;
      FInitialEpoch: integer;
      FCurrentLearningRate: single;
      FL2Decay: TNeuralFloat;
      FLogEveryBatches: integer;
      FFileNameBase: string;
      FClipDelta: single;
      FClipNorm: single;
      FClipValue: single;
      FNaNGuard: boolean;
      FTargetAccuracy: single;
      FOnAfterStep, FOnAfterEpoch, FOnStart: TNotifyEvent;
      FOutputErrorFn: TNNetOutputErrorFn;
      FRunning, FShouldQuit: boolean;
      FSaveBest: TNeuralSaveBest;
      FTrainingAccuracy, FValidationAccuracy, FTestAccuracy: TNeuralFloat;
      FValidationError, FValidationLoss: TNeuralFloat;
      FMinBackpropagationError: TNeuralFloat;
      FMinBackpropagationErrorProportion: TNeuralFloat;
      FLabelSmoothing: single;
      FLoadBestAdEnd: boolean;
      FTestBestAtEnd: boolean;
      {$IFDEF OpenCL}
      FPlatformId: cl_platform_id;
      FDeviceId: cl_device_id;
      {$ENDIF}
      FProcs: TNeuralThreadList;
      FWorkerProc: TNeuralProc;
      FOptimizer: TNeuralOptimizer;
      FOptimizerOwned: boolean;
      FScheduler: TNeuralLRScheduler;
      FAccumulationSteps: integer;
      FCurrentAccumulationStep: integer;
      // EMA (exponential moving average) shadow weights. Opt-in via EnableEMA.
      FEnableEMA: boolean;
      FEMADecay: TNeuralFloat;
      FEMA: TNNetEMAWrapper;            // lazily created on the first update
      FEMASwapped: boolean;             // true while EMA weights are swapped in
      FEMASaved: TNNet;                 // live weights stashed during a swap
      // Trainer callbacks (transformers TrainerCallback port). nil/empty by
      // default so all hook dispatch is a cheap no-op and behaviour is
      // unchanged. The fit object does not own the callbacks unless
      // FOwnsCallbacks is set.
      FCallbacks: TList;
      FOwnsCallbacks: boolean;
      // Parameter-group (PyTorch param_groups) support. Off by default.
      FExcludeBiasAndNormFromWeightDecay: boolean;
      FNormAndBiasLearningRateMul: TNeuralFloat;
      procedure UpdateEMA();            // called once per real weight update
      // Reapplies the per-group norm-layer LR multiplier after the base LR has
      // been broadcast to every layer. No-op when the multiplier is 1.
      procedure ApplyParamGroupLearningRate();
      // Re-arms every FFinishedThread slot to "not finished". Runs on the main
      // thread before the workers are started, so it needs no barrier of its own.
      procedure ClearFinishedThread();
      // Runs pRunThread AccumulationSteps times, summing the deltas and the
      // hit/loss/error counters, then calls Optimize() once.
      procedure RunAccumulatedTrainingBatch(pRunThread: TNeuralProc);
      // Runs pWorkerProc on every thread of FProcs and waits. A worker that raises sets ShouldQuit,
      // so workers waiting for its count leave; ShouldQuit is then restored and its error re-raised.
      procedure RunWorkers(pWorkerProc: TNeuralProc);
      procedure RunWorkerOrQuit(index, threadnum: integer);
      procedure SetAccumulationSteps(Value: integer);
      procedure CheckLearningRate(iEpochCount: integer);
      procedure Optimize();
      procedure SetOptimizer(pOptimizer: TNeuralOptimizer);
      procedure SetClipDelta(Value: TNeuralFloat);
      procedure SetClipNorm(Value: TNeuralFloat);
      // Trainer-callback dispatch helpers: invoke the matching hook on every
      // registered callback. Each short-circuits immediately when no callback
      // is present, so the empty-list path is a cheap no-op.
      procedure DispatchEpochBegin(Epoch: integer);
      procedure DispatchEpochEnd(Epoch: integer);
      procedure DispatchStepEnd(GlobalStep: integer);
      procedure DispatchEvaluate(Epoch: integer; ValLoss, ValAcc: TNeuralFloat);

      // Locates the first layer holding a non-finite output or output error,
      // reports it and requests a training abort. FirstLayerWithNonFinite walks
      // every layer's Output and OutputError, so this costs about a forward
      // pass and must not run per sample - see the tripwire at the training
      // loops' call sites.
      function NaNGuardTripped(pNN: TNNet): boolean;
      // One training sample's backward pass: Backpropagate(pExpected), or with
      // OutputErrorFn, BackpropagateFromOutputError(hook's edit of pFound - pExpected).
      procedure BackpropagateSample(pNN: TNNet; pInput, pExpected, pFound,
        pOutputError: TNNetVolume; ThreadId: integer);

      // Merges every worker's deltas into FThreadNN[0] over a binary tree, so
      // the reduction costs log2(FThreadNum) sequential full-parameter adds
      // instead of one per surviving thread. Called by each worker with its own
      // Index right after its sample loop; on return only thread 0 holds the
      // total. See the implementation for the completion protocol.
      procedure ReduceThreadDeltas(Index: integer; LocalNN: TNNet);
    public
      constructor Create(); override;
      destructor Destroy(); override;
      procedure WaitUntilFinished;
      // Applies label smoothing in place to a classification target volume:
      // Target := (1 - LabelSmoothing) * Target + LabelSmoothing / NumClasses
      // where NumClasses = TargetVolume.Size. With LabelSmoothing = 0 (the
      // default) the volume is left bit-for-bit untouched. Called by the
      // classification training paths (e.g. TNeuralImageFit) right after the
      // one-hot target is built; public so custom GetTrainingPair/Proc
      // implementations can reuse it.
      procedure ApplyLabelSmoothing(TargetVolume: TNNetVolume);
      {$IFDEF OpenCL}
      procedure DisableOpenCL();
      procedure EnableOpenCL(platform_id: cl_platform_id; device_id: cl_device_id);
      {$ENDIF}

      property AvgWeightEpochCount: integer read FAvgWeightEpochCount write FAvgWeightEpochCount;
      property AvgNN: TNNet read FAvgWeight;
      /// ClipDelta: per-layer max-abs limit of the pending weight change; setting it zeroes ClipNorm.
      // With ClipNorm and ClipDelta both 0, a whole-network max-abs limit of 0.1 applies instead.
      property ClipDelta: single read FClipDelta write SetClipDelta;
      /// ClipNorm (default 1.0): per-layer L2-norm limit of the pending weight change after the
      // optimizer computed it (for SGD, the LR-scaled summed gradient); setting it zeroes ClipDelta.
      property ClipNorm: single read FClipNorm write SetClipNorm;
      /// ClipValue clamps each element of the pending weight change to [-ClipValue, +ClipValue]
      // after the optimizer computed it. 0 (default) disables it. Independent of ClipNorm and ClipDelta.
      property ClipValue: single read FClipValue write FClipValue;
      property CurrentEpoch: integer read FCurrentEpoch;
      property CurrentStep: integer read FCurrentStep;
      property CurrentLearningRate: single read FCurrentLearningRate;
      property CurrentTrainingError: TNeuralFloat read FCurrentTrainingError;
      property CustomLearningRateScheduleFn: TCustomLearningRateScheduleFn read FCustomLearningRateScheduleFn write FCustomLearningRateScheduleFn;
      property CustomLearningRateScheduleObjFn: TCustomLearningRateScheduleObjFn read FCustomLearningRateScheduleObjFn write FCustomLearningRateScheduleObjFn;
      property CyclicalLearningRateLen: integer read FCyclicalLearningRateLen write FCyclicalLearningRateLen;
      property FileNameBase: string read FFileNameBase write FFileNameBase;
      property Inertia: single read FInertia write FInertia;
      property InitialEpoch: integer read FInitialEpoch write FInitialEpoch;
      property InitialLearningRate: single read FInitialLearningRate write FInitialLearningRate;
      property LearningRateDecay: single read FLearningRateDecay write FLearningRateDecay;
      /// Label smoothing epsilon for classification training targets.
      // 0 (default) keeps targets exactly as today (pure one-hot). When > 0,
      // training targets become (1-eps)*onehot + eps/NumClasses. Applied at
      // training time only (validation/test targets stay hard one-hot).
      property LabelSmoothing: single read FLabelSmoothing write FLabelSmoothing;
      property LoadBestAtEnd: boolean read FLoadBestAdEnd write FLoadBestAdEnd;
      property LogEveryBatches: integer read FLogEveryBatches write FLogEveryBatches;
      property L2Decay: single read FL2Decay write FL2Decay;
      property MaxThreadNum: integer read FMaxThreadNum write FMaxThreadNum;
      property MinBackpropagationError: TNeuralFloat read FMinBackpropagationError write FMinBackpropagationError;
      property MinBackpropagationErrorProportion: TNeuralFloat read FMinBackpropagationErrorProportion write FMinBackpropagationErrorProportion;
      property Momentum: single read FInertia write FInertia;
      /// When enabled, after each training batch's forward+backward pass the
      /// network is scanned for NaN/Inf in any layer's Output/OutputError. If
      /// found, the offending layer index/class is printed and training aborts.
      /// OFF by default so the default training path is unchanged.
      property NaNGuard: boolean read FNaNGuard write FNaNGuard;
      property MultipleSamplesAtValidation: boolean read FMultipleSamplesAtValidation write FMultipleSamplesAtValidation;
      property NN: TNNet read FNN;
      property OnAfterStep: TNotifyEvent read FOnAfterStep write FOnAfterStep;
      property OnAfterEpoch: TNotifyEvent read FOnAfterEpoch write FOnAfterEpoch;
      property OnStart: TNotifyEvent read FOnStart write FOnStart;
      // Backward-pass error hook; nil = default. Sample gating, the reported error and
      // loss ignore it. How the last layer reads it: TNNet.BackpropagateFromOutputError.
      property OutputErrorFn: TNNetOutputErrorFn read FOutputErrorFn write FOutputErrorFn;
      property Optimizer: TNeuralOptimizer read FOptimizer write SetOptimizer;
      property SaveBest: TNeuralSaveBest read FSaveBest write FSaveBest;
      // Optional learning-rate scheduler (neuralscheduler.pas). Defaults to nil.
      // When assigned, CheckLearningRate calls Scheduler.NextLR(Epoch, Step)
      // each epoch and OVERRIDES the built-in fixed/decay/cyclical/custom LR
      // logic. When nil, the legacy LR code path is byte-for-byte unchanged.
      // The caller retains ownership of the scheduler instance.
      property Scheduler: TNeuralLRScheduler read FScheduler write FScheduler;
      // Gradient accumulation. When AccumulationSteps = N > 1, every optimizer
      // step is preceded by N forward+backward micro-batches whose per-neuron
      // deltas are summed into the main network WITHOUT calling UpdateWeights,
      // giving an effective batch of N*BatchSize at the memory cost of a single
      // BatchSize micro-batch. Because the framework ACCUMULATES (sums, never
      // averages) deltas across a batch, N micro-batches of size M produce
      // exactly the same summed delta as one true batch of size N*M, so no
      // 1/N rescaling is applied. Reported loss/accuracy are likewise summed
      // over all N micro-batches before the per-example averaging in the fit
      // loop, matching a true N*M batch. One optimizer step (and one LR-schedule
      // step count) happens per N micro-batches, not per micro-batch.
      // Default 1 = today's behaviour, bit-for-bit. Provider code can read
      // CurrentAccumulationStep (0..N-1) to fetch distinct data per micro-batch.
      property AccumulationSteps: integer read FAccumulationSteps write SetAccumulationSteps;
      // 0-based index of the micro-batch currently being run inside a gradient
      // accumulation group (always 0 when AccumulationSteps = 1). A deterministic
      // GetTrainingPair/Proc can combine this with its own index to draw the
      // matching slice of a large effective batch.
      property CurrentAccumulationStep: integer read FCurrentAccumulationStep;
      // EMA (exponential moving average) shadow weights. When EnableEMA is true,
      // after every REAL weight update (i.e. once per optimizer step, on the
      // same cadence as the live update, regardless of AccumulationSteps) a
      // shadow copy of every trainable weight tensor is folded with
      //   shadow := EMADecay*shadow + (1 - EMADecay)*live.
      // The shadow is lazily seeded from the live weights on the first update,
      // so the EMA starts from the real initialization, not from zeros.
      // v1 uses a FIXED decay (no warmup/bias-correction ramp) for simplicity;
      // the common min(decay,(1+step)/(10+step)) ramp can be layered on later.
      // Disabled by default => zero behaviour change. The averaging machinery
      // is TNNetEMAWrapper (neuralnetwork.pas), shared with the planned SWA
      // feature (TNNetSWAWrapper).
      property EnableEMA: boolean read FEnableEMA write FEnableEMA;
      // EMA decay factor (typical 0.999 / 0.9999). 0 makes the shadow equal the
      // live weights after one update; values in (0,1) keep a decaying memory.
      property EMADecay: TNeuralFloat read FEMADecay write FEMADecay;
      // Parameter groups (PyTorch param_groups port). When enabled, weight
      // decay (both the L2Decay path and AdamW's decoupled decay) is EXCLUDED
      // from (a) normalization-layer gains/bias (TNNetLayerNorm / TNNetRMSNorm /
      // TNNetGroupNorm etc., which already opt out of decay) and (b) the
      // per-neuron BIAS term of ordinary weight layers - the standard recipe
      // that decays only matrix weights. AdamW's ApplyDecoupledWeightDecay
      // already skips bias and norm layers, so for the AdamW optimizer the flag
      // only documents intent; the behavioural change is on the L2Decay path,
      // which otherwise shrinks the bias too. OFF by default => the decay path
      // is bit-for-bit unchanged.
      property ExcludeBiasAndNormFromWeightDecay: boolean
        read FExcludeBiasAndNormFromWeightDecay
        write FExcludeBiasAndNormFromWeightDecay;
      // Per-group learning-rate multiplier applied to normalization layers
      // (the param_group LR scaling). 1.0 (default) is a no-op. Reapplied each
      // optimizer step after the base learning rate is broadcast to all layers.
      // Independent of ExcludeBiasAndNormFromWeightDecay.
      property NormAndBiasLearningRateMul: TNeuralFloat
        read FNormAndBiasLearningRateMul
        write FNormAndBiasLearningRateMul;
      // The shadow network holding the EMA weights (nil until the first update;
      // owned by the wrapper). Read-only convenience accessor.
      function EMAShadowNet(): TNNet;
      // Swaps the EMA (shadow) weights INTO the live net for eval/save, stashing
      // the live training weights so they can be restored. No-op (returns false)
      // if EMA is disabled or has not been initialized yet. Pairs with
      // RestoreLiveWeights; nested ApplyEMAWeights calls are ignored.
      function ApplyEMAWeights(): boolean;
      // Restores the live training weights stashed by ApplyEMAWeights, leaving
      // them bit-identical to before the swap so training can continue. No-op if
      // no swap is currently active.
      procedure RestoreLiveWeights();
      // Registers a trainer callback (transformers TrainerCallback port). The
      // callback's hooks are invoked by the fit loop at epoch/step/evaluate
      // boundaries. By default the caller retains ownership (the fit object
      // will NOT free it); set OwnsCallbacks := true to have Destroy free all
      // registered callbacks. Adding the same callback twice is allowed but
      // it will then fire twice per hook.
      procedure AddCallback(pCallback: TNeuralFitCallback);
      // Number of currently registered callbacks.
      function CallbackCount(): integer;
      // When true, Destroy frees every registered callback. Default false:
      // the caller owns the callbacks.
      property OwnsCallbacks: boolean read FOwnsCallbacks write FOwnsCallbacks;
      property StaircaseEpochs: integer read FStaircaseEpochs write FStaircaseEpochs;
      property TargetAccuracy: single read FTargetAccuracy write FTargetAccuracy;
      property TestBestAtEnd: boolean read FTestBestAtEnd write FTestBestAtEnd;
      property ValidationAccuracy: TNeuralFloat read FValidationAccuracy;
      property ValidationError: TNeuralFloat read FValidationError;
      property ValidationLoss: TNeuralFloat read FValidationLoss;
      property Verbose: boolean read FVerbose write FVerbose;
      property TestAccuracy: TNeuralFloat read FTestAccuracy;
      property ThreadNN: TNNetDataParallelism read FThreadNN;
      property TrainingAccuracy: TNeuralFloat read FTrainingAccuracy;
      property Running: boolean read FRunning;
      property ShouldQuit: boolean read FShouldQuit write FShouldQuit;
  end;

  // Optional in-place single-image augmentation hook (pInput, ThreadId).
  // Declared here so TNeuralFitWithImageBase descendants (e.g. TNeuralImageFit)
  // can opt into a custom policy such as RandAugment / TrivialAugment from
  // neuraldatasets, layered on top of the built-in flip+crop pipeline.
  TNNetImageAugmentationFn = procedure(pInput: TNNetVolume; ThreadId: integer) of object;

  // Batch-level (sample-pairing) augmentation mode for the image fit loop.
  //   bamNone   - disabled (default); targets stay hard one-hot.
  //   bamMixup  - blend lam*x_i+(1-lam)*x_j with the same convex label blend.
  //   bamCutMix - paste a partner rectangle into x_i; label blend by area.
  TNeuralBatchAugMode = (bamNone, bamMixup, bamCutMix);

  { TNeuralFitWithImageBase }

  TNeuralFitWithImageBase = class(TNeuralFitBase)
    protected
      FMaxCropSize: integer;
      FHasImgCrop: boolean;
      FHasMakeGray: boolean;
      FHasFlipX: boolean;
      FHasFlipY: boolean;
      FHasResizing: boolean;
      FColorEncoding: integer;
      FChannelShiftRate: TNeuralFloat;
      FImageAugmentationFn: TNNetImageAugmentationFn;
      FBatchAugMode: TNeuralBatchAugMode;
      FBatchAugAlpha: TNeuralFloat;
      FBatchAugProb: TNeuralFloat;
    public
      constructor Create(); override;
      destructor Destroy(); override;
      procedure ClassifyImage(pNN: TNNet; pImgInput, pOutput: TNNetVolume);
      procedure ClassifyImageFromFile(pNN: TNNet; pFilename: string; pOutput: TNNetVolume); overload;
      function ClassifyImageFromFile(pNN: TNNet; pFilename: string):integer; overload;
      procedure EnableDefaultImageTreatment(); virtual;

      // ChannelShiftRate: 0 means no augmentation. 0.1 means 10% of maximum change per channel.
      property ChannelShiftRate: TNeuralFloat read FChannelShiftRate write FChannelShiftRate;
      property HasImgCrop: boolean read FHasImgCrop write FHasImgCrop;
      property HasMakeGray: boolean read FHasMakeGray write FHasMakeGray;
      property HasFlipX: boolean read FHasFlipX write FHasFlipX;
      property HasFlipY: boolean read FHasFlipY write FHasFlipY;
      property HasResizing: boolean read FHasResizing write FHasResizing;
      property MaxCropSize: integer read FMaxCropSize write FMaxCropSize;
      // Optional opt-in single-image augmentation policy applied AFTER the
      // built-in flip/crop pipeline (nil = disabled, the default).
      property ImageAugmentationFn: TNNetImageAugmentationFn read FImageAugmentationFn write FImageAugmentationFn;
      // Batch-level mixup / CutMix augmentation. bamNone (default) keeps hard
      // one-hot targets. When enabled, after the per-image policy runs, each
      // sample is (with probability BatchAugProb) paired with another randomly
      // drawn training sample and both the input volume and the (now soft)
      // target are rewritten as a convex blend before the forward pass.
      property BatchAugMode: TNeuralBatchAugMode read FBatchAugMode write FBatchAugMode;
      // Beta(Alpha, Alpha) parameter for the mixing coefficient lambda. The
      // common practical default 1.0 yields Uniform(0,1).
      property BatchAugAlpha: TNeuralFloat read FBatchAugAlpha write FBatchAugAlpha;
      // Per-sample probability of applying the batch-level mix (0..1). 1.0 mixes
      // every sample; the default 1.0 is only active once BatchAugMode <> bamNone.
      property BatchAugProb: TNeuralFloat read FBatchAugProb write FBatchAugProb;
  end;

  TNNetDataAugmentationFn = procedure(pInput: TNNetVolume; ThreadId: integer) of object;
  TNNetLossFn = function(ExpectedOutput, FoundOutput: TNNetVolume; ThreadId: integer): TNeuralFloat of object;
  TNNetInferHitFn = function(A, B: TNNetVolume; ThreadId: integer): boolean;
  TNNetGetPairFn = function(Idx: integer; ThreadId: integer): TNNetVolumePair of object;
  TNNetGet2VolumesProc = procedure(Idx: integer; ThreadId: integer; pInput, pOutput: TNNetVolume) of object;

  /// Fitting algorithm with data (pairs) loading
  TNeuralDataLoadingFit = class(TNeuralFitWithImageBase)
  private
    protected
      FDataAugmentationFn: TNNetDataAugmentationFn;
      FInferHitFn: TNNetInferHitFn;
      FLossFn: TNNetLossFn;
      FTestSize: integer;

      FLocalTestPair: TNNetGetPairFn;
      FLocalTestProc: TNNetGet2VolumesProc;
      FGetTrainingPair, FGetValidationPair, FGetTestPair: TNNetGetPairFn;
      FGetTrainingProc, FGetValidationProc, FGetTestProc: TNNetGet2VolumesProc;
      function DefaultLossFn(ExpectedOutput, FoundOutput: TNNetVolume; ThreadId: integer): TNeuralFloat;
      function MultiClassLossFn(ExpectedOutput, FoundOutput: TNNetVolume; ThreadId: integer): TNeuralFloat;
      function DefaultLossInFirstPixelFn(ExpectedOutput, FoundOutput: TNNetVolume; ThreadId: integer): TNeuralFloat;
      function DefaultLossInLastPixelFn(ExpectedOutput, FoundOutput: TNNetVolume; ThreadId: integer): TNeuralFloat;
    public
      constructor Create(); override;
      procedure FitLoading(pNN: TNNet;
        TrainingCnt, ValidationCnt, TestCnt, pBatchSize, Epochs: integer;
        pGetTrainingPair, pGetValidationPair, pGetTestPair: TNNetGetPairFn); overload;
      procedure FitLoading(pNN: TNNet;
        TrainingCnt, ValidationCnt, TestCnt, pBatchSize, Epochs: integer;
        pGetTrainingProc, pGetValidationProc, pGetTestProc: TNNetGet2VolumesProc); overload;

      procedure EnableMonopolarHitComparison();
      procedure EnableBipolarHitComparison();
      procedure EnableBipolar99HitComparison();
      procedure EnableClassComparison();
      procedure EnableMultiClassComparison();
      procedure EnableClassComparisonInFirstPixel();
      procedure EnableClassComparisonInLastPixel();
      // Regression comparison methods for floating-point targets
      procedure EnableRegressionComparison();
      procedure EnableRegressionComparisonWide();
      procedure EnableDefaultImageTreatment(); override;
      procedure EnableDefaultLoss;
      procedure EnableMultiClassLoss;
      procedure EnableDefaultLossInFirstPixel();
      procedure EnableDefaultLossInLastPixel();

      // On most cases, you should never call the following methods directly
      procedure RunNNThread(index, threadnum: integer);
      procedure TestNNThread(index, threadnum: integer);

      procedure AllocateMemory(pNN: TNNet;
        pBatchSize: integer;
        pGetTrainingPair, pGetValidationPair, pGetTestPair: TNNetGetPairFn); overload;
      procedure AllocateMemory(pNN: TNNet;
        pBatchSize: integer;
        pGetTrainingProc, pGetValidationProc, pGetTestProc: TNNetGet2VolumesProc); overload;
      procedure FreeMemory();
      procedure RunTrainingBatch();
      procedure RunValidationBatch(ValidationSize: integer);
      procedure RunTestBatch(TestSize: integer);

      property DataAugmentationFn: TNNetDataAugmentationFn read FDataAugmentationFn write FDataAugmentationFn;
      property InferHitFn: TNNetInferHitFn read FInferHitFn write FInferHitFn;
      property LossFn: TNNetLossFn read FLossFn write FLossFn;
  end;

  /// Generic Neural Network Fitting Algorithm
  TNeuralFit = class(TNeuralDataLoadingFit)
    protected
      FTrainingVolumes, FValidationVolumes, FTestVolumes: TNNetVolumePairList;
      FWorkingVolumes: TNNetVolumePairList;

      function FitTrainingPair(Idx: integer; ThreadId: integer): TNNetVolumePair;
      function FitValidationPair(Idx: integer; ThreadId: integer): TNNetVolumePair;
      function FitTestPair(Idx: integer; ThreadId: integer): TNNetVolumePair;
    public
      constructor Create(); override;
      destructor Destroy(); override;

      procedure Fit(pNN: TNNet;
        pTrainingVolumes, pValidationVolumes, pTestVolumes: TNNetVolumePairList;
        pBatchSize, Epochs: integer);
  end;

  {$IFDEF FPC}
  { TNeuralImageLoadingFit }
  TNeuralImageLoadingFit = class(TNeuralDataLoadingFit)
    private
      FStrictImageLoading: boolean;
      procedure LoadImagePair(FileNames: TFileNameList; ImageId: integer;
        pInput, pOutput: TNNetVolume);
    protected
      FSizeX, FSizeY: integer;
      FTrainingFileNames, FValidationFileNames, FTestFileNames: TFileNameList;
      FTrainingVolumeCache: TNNetVolumeList;
      FTrainingVolumeCacheEnabled: boolean;
      FTrainingVolumeCacheSize: integer;
      FTrainingVolumeCachePct: integer;
      FTrainingSampleProcessedCnt: TNNetVolume;

      procedure GetTrainingProc(Idx: integer; ThreadId: integer; pInput, pOutput: TNNetVolume);
      procedure GetValidationProc(Idx: integer; ThreadId: integer; pInput, pOutput: TNNetVolume);
      procedure GetTestProc(Idx: integer; ThreadId: integer; pInput, pOutput: TNNetVolume);
    public
      constructor Create(); override;
      destructor Destroy(); override;

      procedure FitLoading(pNN: TNNet;
        pSizeX, pSizeY: integer;
        pTrainingFileNames, pValidationFileNames, pTestFileNames: TFileNameList;
        pBatchSize, Epochs: integer); overload;

      property SizeX:integer read FSizeX;
      property SizeY:integer read FSizeY;
      // Require decoded files to match SizeX and SizeY before any data augmentation.
      property StrictImageLoading: boolean read FStrictImageLoading write FStrictImageLoading;
      property TrainingVolumeCacheEnabled: boolean read FTrainingVolumeCacheEnabled write FTrainingVolumeCacheEnabled;
      property TrainingVolumeCacheSize: integer read FTrainingVolumeCacheSize write FTrainingVolumeCacheSize;
      property TrainingVolumeCachePct: integer read FTrainingVolumeCachePct write FTrainingVolumeCachePct;
  end;
  {$ENDIF}

  /// Image Classification Fitting Algorithm
  TNeuralImageFit = class(TNeuralFitWithImageBase)
    protected
      FWorkingVolumes: TNNetVolumeList;
      FNumClasses: integer;
      FImgVolumes, FImgValidationVolumes, FImgTestVolumes: TNNetVolumeList;
      FIsSoftmax: boolean;
      FTrainingSampleProcessedCnt: TNNetVolume;
    public
      constructor Create(); override;
      destructor Destroy(); override;

      procedure Fit(pNN: TNNet;
        pImgVolumes, pImgValidationVolumes, pImgTestVolumes: TNNetVolumeList;
        pNumClasses, pBatchSize, Epochs: integer);
      procedure RunNNThread(index, threadnum: integer);
      procedure TestNNThread(index, threadnum: integer);
      // Builds the batch-level mixup/CutMix SOFT target into TargetVolume:
      //   target := Lambda*onehot(TagA) + (1-Lambda)*onehot(TagB)
      // (then remapped to the +0.9/-0.1 convention when not softmax). With
      // Lambda = 1 this is exactly the unaugmented one-hot target for TagA. The
      // softmax-convention row sums to 1. This is the exact rewrite used inside
      // RunNNThread; exposed so the property can be unit-tested directly.
      procedure BuildMixedSoftTarget(TargetVolume: TNNetVolume;
        TagA, TagB: integer; Lambda: TNeuralFloat);
  end;

  function MonopolarCompare(A, B: TNNetVolume; ThreadId: integer): boolean;
  function BipolarCompare(A, B: TNNetVolume; ThreadId: integer): boolean;
  function BipolarCompare99(A, B: TNNetVolume; ThreadId: integer): boolean;
  function ClassCompare(A, B: TNNetVolume; ThreadId: integer): boolean;
  function MultiClassCompare(A, B: TNNetVolume; ThreadId: integer): boolean;
  function ClassCompareOnFirstPixel(A, B: TNNetVolume; ThreadId: integer): boolean;
  function ClassCompareOnLastPixel(A, B: TNNetVolume; ThreadId: integer): boolean;
  // Regression comparison functions for floating-point outputs
  function RegressionCompare(A, B: TNNetVolume; ThreadId: integer): boolean;
  function RegressionCompareWide(A, B: TNNetVolume; ThreadId: integer): boolean;

implementation
uses
  math;

function MonopolarCompare(A, B: TNNetVolume; ThreadId: integer): boolean;
var
  Pos: integer;
  ACount, BCount: integer;
begin
  ACount := A.Size;
  BCount := B.Size;
  Result := (ACount>0) and (ACount = BCount);
  Pos := 0;
  while Result and (Pos < ACount) do
  begin
    Result := Result and (
      ( (A.FData[Pos]>0.5) and (B.FData[Pos]>0.5) ) or
      ( (A.FData[Pos]<0.5) and (B.FData[Pos]<0.5) )
    );
    Inc(Pos);
  end;
end;

function BipolarCompare(A, B: TNNetVolume; ThreadId: integer): boolean;
var
  Pos: integer;
  ACount, BCount: integer;
begin
  ACount := A.Size;
  BCount := B.Size;
  Result := (ACount>0) and (ACount = BCount);
  Pos := 0;
  while Result and (Pos < ACount) do
  begin
    Result := Result and (
      ( (A.FData[Pos]>0) and (B.FData[Pos]>0) ) or
      ( (A.FData[Pos]<0) and (B.FData[Pos]<0) )
    );
    Inc(Pos);
  end;
end;

function BipolarCompare99(A, B: TNNetVolume; ThreadId: integer): boolean;
var
  Pos, Hits: integer;
  ACount: integer;
begin
  ACount := Min(A.Size, B.Size);
  Pos := 0;
  Hits := 0;
  while (Pos < ACount) do
  begin
    if (
      ( (A.FData[Pos]>0) and (B.FData[Pos]>0) ) or
      ( (A.FData[Pos]<0) and (B.FData[Pos]<0) )
    ) then Inc(Hits);
    Inc(Pos);
  end;
  Result := (Hits > Round(ACount*0.99));
end;

function ClassCompare(A, B: TNNetVolume; ThreadId: integer): boolean;
begin
  Result := (A.GetClass() = B.GetClass());
end;

function ClassCompareOnFirstPixel(A, B: TNNetVolume; ThreadId: integer
  ): boolean;
begin
  Result := (A.GetClassOnPixel(0, 0) = B.GetClassOnPixel(0, 0));
end;

function ClassCompareOnLastPixel(A, B: TNNetVolume; ThreadId: integer): boolean;
// var
//  AClass, BClass: integer;
begin
//  AClass := A.GetClassOnPixel(A.SizeX-1, A.SizeY-1);
//  BClass := B.GetClassOnPixel(B.SizeX-1, B.SizeY-1);
//  if (Random(1000)=0) then WriteLn(AClass,'-->',BClass);
  Result := (A.GetClassOnPixel(A.SizeX-1, A.SizeY-1) = B.GetClassOnPixel(B.SizeX-1, B.SizeY-1));
end;

function MultiClassCompare(A, B: TNNetVolume; ThreadId: integer
  ): boolean;
var
  I, StartPointPos: integer;
  MaxX, MaxY, MaxD: integer;
  LocalPos, LocalClassA, LocalClassB: integer;
  CountX, CountY, CountD: integer;
  MaxValueA, MaxValueB: TNeuralFloat;
  v: TNeuralFloat;
begin
  Result := True;
  if Not(A.SameSize(B)) then
  begin
    Result := false;
    exit;
  end;
  // TODO: This portion of code can be optimized
  MaxX := A.SizeX - 1;
  MaxY := A.SizeY - 1;
  MaxD := A.Depth - 1;

  if MaxD > 0 then
  begin
    for CountX := 0 to MaxX do
    begin
      for CountY := 0 to MaxY do
      begin
        StartPointPos := A.GetRawPos(CountX, CountY);
        // Get the A Class
        I := StartPointPos;
        MaxValueA := A.FData[I];
        LocalPos := 0;
        LocalClassA := 0;
        for CountD := 1 to MaxD do
        begin
          Inc(I);
          Inc(LocalPos);
          v := A.FData[I];
          if v > MaxValueA then
          begin
            MaxValueA := v;
            LocalClassA := LocalPos;
          end;
        end;
        // Get the B Class
        I := StartPointPos;
        MaxValueB := B.FData[I];
        LocalPos := 0;
        LocalClassB := 0;
        for CountD := 1 to MaxD do
        begin
          Inc(I);
          Inc(LocalPos);
          v := B.FData[I];
          if v > MaxValueB then
          begin
            MaxValueB := v;
            LocalClassB := LocalPos;
          end;
        end;
        if (MaxValueA>0) and (MaxValueB>0) and (LocalClassA <> LocalClassB) then
        begin
          // Exit, not Break: a Break only leaves the CountY loop and the
          // CountX loop then spins to completion doing nothing.
          Result := False;
          exit;
        end;
      end;
    end;
  end;
end;

// Regression comparison with absolute tolerance of 0.1.
// Returns TRUE if all output values differ by less than 0.1.
// Suitable for regression tasks with normalized outputs (e.g., 0-1 range).
function RegressionCompare(A, B: TNNetVolume; ThreadId: integer): boolean;
var
  Pos: integer;
  ACount, BCount: integer;
begin
  ACount := A.Size;
  BCount := B.Size;
  Result := (ACount>0) and (ACount = BCount);
  Pos := 0;
  while Result and (Pos < ACount) do
  begin
    Result := Result and (Abs(A.FData[Pos] - B.FData[Pos]) < 0.1);
    Inc(Pos);
  end;
end;

// Regression comparison with wider absolute tolerance of 1.0.
// Returns TRUE if all output values differ by less than 1.0.
// Suitable for regression tasks with larger value ranges.
function RegressionCompareWide(A, B: TNNetVolume; ThreadId: integer): boolean;
var
  Pos: integer;
  ACount, BCount: integer;
begin
  ACount := A.Size;
  BCount := B.Size;
  Result := (ACount>0) and (ACount = BCount);
  Pos := 0;
  while Result and (Pos < ACount) do
  begin
    Result := Result and (Abs(A.FData[Pos] - B.FData[Pos]) < 1.0);
    Inc(Pos);
  end;
end;


{$IFDEF FPC}
{ TNeuralImageLoadingFit }
procedure TNeuralImageLoadingFit.LoadImagePair(FileNames: TFileNameList;
  ImageId: integer; pInput, pOutput: TNNetVolume);
var
  AuxVolume: TNNetVolume;
begin
  if FStrictImageLoading then
  begin
    FileNames.GetImageVolumePairFromId(ImageId, pInput, pOutput, false, true);
    if (pInput.SizeX <> FSizeX) or (pInput.SizeY <> FSizeY) then
      raise Exception.CreateFmt('Image "%s" is %dx%d pixels. Expected %dx%d pixels.',
        [ExtractFileName(FileNames[ImageId]), pInput.SizeX, pInput.SizeY, FSizeX, FSizeY]);
    exit;
  end;
  AuxVolume := TNNetVolume.Create();
  try
    FileNames.GetImageVolumePairFromId(ImageId, AuxVolume, pOutput, false);
    // CopyResizing keeps the destination shape on equal element counts when no resize is needed.
    pInput.ReSize(FSizeX, FSizeY, AuxVolume.Depth);
    pInput.CopyResizing(AuxVolume, FSizeX, FSizeY);
    pInput.Tag := AuxVolume.Tag;
  finally
    AuxVolume.Free;
  end;
end;

procedure TNeuralImageLoadingFit.GetTrainingProc(Idx: integer;
  ThreadId: integer; pInput, pOutput: TNNetVolume);
var
  LocalCacheVolume: TNNetVolume;
  ImageId, MaxLen: integer;
begin
  LocalCacheVolume := nil;
  if FTrainingVolumeCacheEnabled then
  begin
    LocalCacheVolume := FTrainingVolumeCache[Random(FTrainingVolumeCacheSize)];
    {$IFDEF HASTHREADS}EnterCriticalSection(FCritSec);{$ENDIF}
    try
      if (LocalCacheVolume.Tag <> -1) and (Random(1000) <= FTrainingVolumeCachePct * 10) then
      begin
        pInput.ReSize(LocalCacheVolume);
        pInput.Copy(LocalCacheVolume);
        pOutput.ReSize(FTrainingFileNames.ClassCount);
        pOutput.SetClassForSoftMax(LocalCacheVolume.Tag);
        pInput.Tag := LocalCacheVolume.Tag;
        pOutput.Tag := LocalCacheVolume.Tag;
        exit;
      end;
    finally
      {$IFDEF HASTHREADS}LeaveCriticalSection(FCritSec);{$ENDIF}
    end;
  end;

  ImageId := TNeuralThreadList.GetRandomNumberOnWorkingRange(ThreadId, FThreadNum, FTrainingFileNames.Count, MaxLen);
  ImageId := FTrainingSampleProcessedCnt.GetSmallestIdxInRange(ImageId, Min(MaxLen + 1, 100));
  LoadImagePair(FTrainingFileNames, ImageId, pInput, pOutput);
  if Assigned(LocalCacheVolume) then
  begin
    {$IFDEF HASTHREADS}EnterCriticalSection(FCritSec);{$ENDIF}
    try
      LocalCacheVolume.Copy(pInput);
      LocalCacheVolume.Tag := pInput.Tag;
    finally
      {$IFDEF HASTHREADS}LeaveCriticalSection(FCritSec);{$ENDIF}
    end;
  end;
end;

procedure TNeuralImageLoadingFit.GetValidationProc(Idx: integer;
  ThreadId: integer; pInput, pOutput: TNNetVolume);
begin
  LoadImagePair(FValidationFileNames, Idx, pInput, pOutput);
end;

procedure TNeuralImageLoadingFit.GetTestProc(Idx: integer; ThreadId: integer;
  pInput, pOutput: TNNetVolume);
begin
  LoadImagePair(FTestFileNames, Idx, pInput, pOutput);
end;

constructor TNeuralImageLoadingFit.Create();
begin
  inherited Create();
  FTrainingVolumeCacheSize := 1000;
  FTrainingVolumeCachePct := 50;
  FTrainingVolumeCacheEnabled := false;
  EnableDefaultImageTreatment();
  FTrainingSampleProcessedCnt := TNNetVolume.Create();
end;

destructor TNeuralImageLoadingFit.Destroy();
begin
  FTrainingSampleProcessedCnt.Free;
  inherited Destroy();
end;

procedure TNeuralImageLoadingFit.FitLoading(pNN: TNNet; pSizeX,
  pSizeY: integer; pTrainingFileNames, pValidationFileNames,
  pTestFileNames: TFileNameList; pBatchSize, Epochs: integer);
begin
  FSizeX := pSizeX;
  FSizeY := pSizeY;
  FTrainingFileNames   := pTrainingFileNames;
  FValidationFileNames := pValidationFileNames;
  FTestFileNames       := pTestFileNames;
  FTrainingVolumeCache := TNNetVolumeList.Create;
  try
    FTrainingSampleProcessedCnt.Resize(FTrainingFileNames.Count);
    if FTrainingVolumeCacheEnabled then
    begin
      FTrainingVolumeCache.AddVolumes(FTrainingVolumeCacheSize, FSizeX, FSizeY, 3);
      FTrainingVolumeCache.FillTag({TagId}0, {TagValue}-1);
    end;
    FitLoading(pNN,
      FTrainingFileNames.Count, FValidationFileNames.Count, FTestFileNames.Count,
      pBatchSize, Epochs, @Self.GetTrainingProc, @Self.GetValidationProc, @Self.GetTestProc
    );
  finally
    FreeAndNil(FTrainingVolumeCache);
  end;
end;
{$ENDIF}

procedure TNeuralFitBase.Optimize();
begin
  if FOptimizer = nil then
  begin
    FOptimizer := TNeuralOptimizerSGD.Create();
    FOptimizerOwned := true;
  end;
  FOptimizer.SetNN(FNN, Self);
  FOptimizer.Optimize();
  //Write(FNN.ForceMaxAbsoluteWeight(2):3:2,' ');
  // Parameter-group weight decay: when enabled, exclude the per-neuron bias
  // from the L2 decay (norm-layer gains are already excluded by their no-op
  // ComputeL2Decay override). When off, the call is bit-identical to the
  // legacy uniform-decay path.
  if FL2Decay > 0.0 then FNN.ComputeL2Decay(FExcludeBiasAndNormFromWeightDecay);
  // EMA shadow update runs on the SAME cadence as the live weight update
  // (once per real optimizer step), right after the live weights changed.
  if FEnableEMA then UpdateEMA();
end;

procedure TNeuralFitBase.ApplyParamGroupLearningRate();
begin
  // The real weight update runs on FNN (thread clones only accumulate deltas
  // that are summed back into FNN before Optimize), so scaling FNN's norm-layer
  // LearningRate is what governs the effective per-group step size.
  if FNormAndBiasLearningRateMul = 1.0 then Exit;
  if Assigned(FNN) then FNN.ScaleNormLayerLearningRate(FNormAndBiasLearningRateMul);
end;

procedure TNeuralFitBase.UpdateEMA();
begin
  if not FEnableEMA then Exit;
  if not Assigned(FEMA) then
  begin
    // Lazy init: seed the shadow from the real (current) live weights, so the
    // EMA starts from the init/checkpoint, not from zeros.
    // NOTE: TNNetEMAWrapper clones the net, and cloning constructs layers whose
    // weight initializers draw from the GLOBAL Mersenne-Twister RNG (the random
    // values are then overwritten by CopyWeights). FPC's MT keeps a 624-word
    // internal state that is not publicly saveable/restorable, so this single
    // lazy clone perturbs the global RNG stream by a bounded amount. EMA is
    // otherwise a pure side-channel: it never touches the live weights or
    // deltas, so the optimization MATH is identical with EMA on or off; only
    // the stochastic batch-shuffle order can differ, within float tolerance.
    FEMA := TNNetEMAWrapper.Create(FNN, FEMADecay);
    // First update degenerates to a copy of the live weights, so the shadow
    // already reflects this step. Keep decay in sync in case it was changed.
    FEMA.Decay := FEMADecay;
    FEMA.Update();
    Exit;
  end;
  // Honour live decay changes between steps.
  FEMA.Decay := FEMADecay;
  FEMA.Update();
end;

function TNeuralFitBase.EMAShadowNet(): TNNet;
begin
  if Assigned(FEMA)
    then Result := FEMA.ShadowNet()
    else Result := nil;
end;

function TNeuralFitBase.ApplyEMAWeights(): boolean;
begin
  Result := false;
  if (not FEnableEMA) or (not Assigned(FEMA)) or (not Assigned(FNN)) then Exit;
  if FEMASwapped then Exit; // already swapped; ignore nested calls
  // Stash the live training weights, then copy the EMA shadow into the net.
  if not Assigned(FEMASaved)
    then FEMASaved := FNN.Clone()
    else FEMASaved.CopyWeights(FNN);
  FEMA.SetEmaShadow(FNN);
  FEMASwapped := true;
  Result := true;
end;

procedure TNeuralFitBase.RestoreLiveWeights();
begin
  if not FEMASwapped then Exit;
  if Assigned(FEMASaved) and Assigned(FNN) then FNN.CopyWeights(FEMASaved);
  FEMASwapped := false;
end;

constructor TNeuralFitWithImageBase.Create();
begin
  inherited Create();
  FMaxCropSize := 0;
  FHasImgCrop := false;
  FHasFlipX := false;
  FHasFlipY := false;
  FHasMakeGray := false;
  FColorEncoding := 0;
  FMultipleSamplesAtValidation := false;
  FChannelShiftRate := 0;
  FImageAugmentationFn := nil;
  FBatchAugMode := bamNone;
  FBatchAugAlpha := 1.0;
  FBatchAugProb := 1.0;
end;

destructor TNeuralFitWithImageBase.Destroy();
begin
  inherited Destroy();
end;

{ TNeuralDataLoadingFit }

function TNeuralDataLoadingFit.DefaultLossFn(ExpectedOutput,
  FoundOutput: TNNetVolume; ThreadId: integer): TNeuralFloat;
var
  ClassId: integer;
  OutputValue: TNeuralFloat;
begin
  ClassId := ExpectedOutput.Tag;
  OutputValue := FoundOutput.FData[ ClassId ];

  {$IFDEF Debug}
  //if ClassId <> ExpectedOutput.GetClass() then
  //begin
  //  FErrorProc(
  //    'Error - classes do not match at TNeuralDataLoadingFit.DefaultLossFn:' +
  //    IntToStr(ClassId)+','+IntToStr(ExpectedOutput.GetClass())
  //  );
  //end;
  {$ENDIF}

  if (OutputValue > 0) then
  begin
    result := -pcr_logf(OutputValue);
  end
  else
  begin
    {$IFDEF Debug}
    //FErrorProc('Error - invalid output value at loss function:' + FloatToStrF(OutputValue,ffFixed,6,4));
    {$ENDIF}
    result := 100;
  end;
end;

function TNeuralDataLoadingFit.MultiClassLossFn(ExpectedOutput,
  FoundOutput: TNNetVolume; ThreadId: integer): TNeuralFloat;
var
  I, StartPointPos: integer;
  MaxX, MaxY, MaxD: integer;
  CountX, CountY, CountD: integer;
  LocalValue, MaxValue: TNeuralFloat;
  ClassesCnt: TNeuralFloat;
  LossSum: TNeuralFloat;
  MaxPos: integer;
  v: TNeuralFloat;
begin
  if Not(ExpectedOutput.SameSize(FoundOutput)) then
  begin
    Result := 100;
    exit;
  end;
  ClassesCnt := 0;
  LossSum := 0;
  // TODO: This portion of code can be optimized
  MaxX := ExpectedOutput.SizeX - 1;
  MaxY := ExpectedOutput.SizeY - 1;
  MaxD := ExpectedOutput.Depth - 1;

  if MaxD > 0 then
  begin
    for CountX := 0 to MaxX do
    begin
      for CountY := 0 to MaxY do
      begin
        StartPointPos := ExpectedOutput.GetRawPos(CountX, CountY);
        // Get the A Class
        I := StartPointPos;
        MaxValue := ExpectedOutput.FData[I];
        MaxPos := StartPointPos;
        for CountD := 1 to MaxD do
        begin
          Inc(I);
          v := ExpectedOutput.FData[I];
          if v > MaxValue then
          begin
            MaxValue := v;
            MaxPos := I;
          end;
          if MaxValue >= 1 then break;
        end;
        If MaxValue > 0 then
        begin
          ClassesCnt := ClassesCnt + 1;
          LocalValue := FoundOutput.FData[MaxPos];
          if LocalValue>0
          then LossSum := LossSum + -pcr_logf(LocalValue)
          else LossSum := LossSum + 100;
        end;
      end;
    end;
  end;
  if ClassesCnt > 0
  then Result := LossSum/ClassesCnt
  else Result := 0;
end;

function TNeuralDataLoadingFit.DefaultLossInFirstPixelFn(ExpectedOutput,
  FoundOutput: TNNetVolume; ThreadId: integer): TNeuralFloat;
var
  ClassId: integer;
  OutputValue: TNeuralFloat;
begin
  ClassId := ExpectedOutput.Tag;
  OutputValue := FoundOutput[0, 0, ClassId];

  {$IFDEF Debug}
  (*
  if ClassId <> ExpectedOutput.GetClass() then
  begin
    FErrorProc(
      'Error - classes do not match at TNeuralDataLoadingFit.DefaultLossFn:' +
      IntToStr(ClassId)+','+IntToStr(ExpectedOutput.GetClass())
    );
  end;
  *)
  {$ENDIF}

  if (OutputValue > 0) then
  begin
    result := -pcr_logf(OutputValue);
  end
  else
  begin
    {$IFDEF Debug}
    //FErrorProc('Error - invalid output value at loss function:' + FloatToStrF(OutputValue,ffFixed,6,4));
    {$ENDIF}
    result := 100;
  end;
end;

function TNeuralDataLoadingFit.DefaultLossInLastPixelFn(ExpectedOutput,
  FoundOutput: TNNetVolume; ThreadId: integer): TNeuralFloat;
var
  ClassId: integer;
  OutputValue: TNeuralFloat;
begin
  ClassId := ExpectedOutput.GetClassOnPixel(ExpectedOutput.SizeX - 1, ExpectedOutput.SizeY - 1);
  OutputValue := FoundOutput[FoundOutput.SizeX - 1, FoundOutput.SizeY - 1, ClassId];
  if (OutputValue > 0) then
  begin
    result := -pcr_logf(OutputValue);
  end
  else
  begin
    {$IFDEF Debug}
    //FErrorProc('Error - invalid output value at loss function:' + FloatToStrF(OutputValue,ffFixed,6,4));
    {$ENDIF}
    result := 100;
  end;
end;

constructor TNeuralDataLoadingFit.Create();
begin
  inherited Create;
  FGetTrainingPair := nil;
  FGetValidationPair := nil;
  FGetTestPair := nil;
  FLossFn := nil;
  FTestSize := 0;
end;

procedure TNeuralDataLoadingFit.FitLoading(pNN: TNNet; TrainingCnt,
  ValidationCnt, TestCnt, pBatchSize, Epochs: integer;
  pGetTrainingPair, pGetValidationPair,
  pGetTestPair: TNNetGetPairFn);
var
  globalStartTime: double;
  TestError, TestLoss, TestRate: TNeuralFloat;
  procedure RunTest();
  begin
          RunTestBatch(TestCnt);
          if FGlobalTotal > 0 then
          begin
            TestRate  := FGlobalHit / FGlobalTotal;
            TestLoss  := FGlobalTotalLoss / FGlobalTotal;
            TestError := FGlobalErrorSum / FGlobalTotal;
            FTestAccuracy := TestRate;
          end;
          if (FGlobalTotal > 0) and (FVerbose) then
          begin
            FMessageProc(
              'Epochs: ' + IntToStr(FCurrentEpoch) +
              ' Examples seen:' + IntToStr(FCurrentEpoch * TrainingCnt) +
              ' Test Accuracy: ' + FloatToStrF(TestRate,ffFixed,6,4) +
              ' Test Error: ' + FloatToStrF(TestError,ffFixed,6,4) +
              ' Test Loss: ' + FloatToStrF(TestLoss,ffFixed,6,4) +
              ' Total time: ' + FloatToStrF(((Now() - globalStartTime)) * 24 * 60,ffFixed,6,2) +
              'min'
            );
          end;
  end;
var
  I, MaxIterCnt: integer;
  startTime, totalTimeSeconds: double;
  fileName, FileNameCSV: string;
  CurrentError, CurrentLoss: TNeuralFloat;
  ValidationRate: TNeuralFloat;
  CSVFile: TextFile;
  CurrentAccuracy, AccuracyWithInertia: TNeuralFloat;
  ValidationRecord: TNeuralFloat;
  CSVFileOpen: boolean;

  procedure CloseCSV();
  begin
    if not CSVFileOpen then exit;
    CSVFileOpen := false;
    CloseFile(CSVFile);
  end;

begin
  AllocateMemory(pNN, pBatchSize, pGetTrainingPair,
    pGetValidationPair, pGetTestPair);
  CSVFileOpen := false;
  try
  FMaxEpochs := Epochs;
  AccuracyWithInertia := 0;
  CurrentError := 0;
  CurrentLoss := 0;
  ValidationRate := 0;
  FValidationLoss := 0;
  FValidationError := 0;
  TestRate := 0;
  TestLoss := 0;
  TestError := 0;
  if FSaveBest = SaveBestAccuracy
  then ValidationRecord := 0
  else ValidationRecord := 100;
  totalTimeSeconds := 0;

  FMessageProc('File name is: ' + FFileNameBase);
  FileNameCSV := FFileNameBase + '.csv';
  FileName := FFileNameBase + '.nn';

  AssignFile(CSVFile, FileNameCSV);
  ReWrite(CSVFile);
  CSVFileOpen := true;
  WriteLn(CSVFile, 'epoch,training accuracy,training loss,training error,validation accuracy,validation loss,validation error,learning rate,time,test accuracy,test loss,test error');

  if FVerbose then
  begin
    MessageProc(
      'Learning rate:' + FloatToStrF(FCurrentLearningRate,ffFixed,8,6) +
      ' Clip norm:' + FloatToStrF(FClipNorm,ffFixed,8,6) +
      ' Clip value:' + FloatToStrF(FClipValue,ffFixed,8,6) +
      ' Clip delta:' + FloatToStrF(FClipDelta,ffFixed,8,6) +
      ' L2 decay:' + FloatToStrF(FL2Decay,ffFixed,8,6) +
      ' Inertia:' + FloatToStrF(FInertia,ffFixed,8,6) +
      ' Batch size:' + IntToStr(FBatchSize) +
      ' Step size:' + IntToStr(FStepSize) +
      ' Staircase ephocs:' + IntToStr(FStaircaseEpochs)
    );
    if TrainingCnt > 0 then MessageProc('Training volumes: '+IntToStr(TrainingCnt));
    if ValidationCnt > 0 then MessageProc('Validation volumes: '+IntToStr(ValidationCnt));
    if TestCnt > 0 then MessageProc('Test volumes: '+IntToStr(TestCnt));
  end;

  if FVerbose then
  begin
    MessageProc('Computing...');
  end;
  if Assigned(FOnStart) then FOnStart(Self);
  globalStartTime := Now();
  while ( (FMaxEpochs > FCurrentEpoch) and Not(FShouldQuit) ) do
  begin
    DispatchEpochBegin(FCurrentEpoch);
    FGlobalErrorSum := 0;
    startTime := Now();
    CheckLearningRate(FCurrentEpoch);
    MaxIterCnt := (TrainingCnt div FStepSize) {$IFDEF MakeQuick}div 10{$ENDIF};
    for I := 1 to MaxIterCnt do
    begin
      if FShouldQuit then break;
      RunTrainingBatch();

      FGlobalTotal := (FGlobalHit + FGlobalMiss);
      if (FGlobalTotal > 0) then
      begin
        CurrentError := FGlobalErrorSum / FGlobalTotal;
        FCurrentTrainingError := CurrentError;
        CurrentLoss  := FGlobalTotalLoss / FGlobalTotal;
        CurrentAccuracy := (FGlobalHit*100) div FGlobalTotal;
        if (FCurrentEpoch = FInitialEpoch) and (I = 1) then
        begin
          AccuracyWithInertia := CurrentAccuracy;
        end else if (FStepSize < 1280) then
        begin
          AccuracyWithInertia := AccuracyWithInertia*0.99 + CurrentAccuracy*0.01;
        end
        else if (FStepSize < 5120) then
        begin
          AccuracyWithInertia := AccuracyWithInertia*0.9 + CurrentAccuracy*0.1;
        end
        else
        begin
          AccuracyWithInertia := CurrentAccuracy;
        end;
        FTrainingAccuracy := AccuracyWithInertia/100;
      end;

      if ( (FGlobalTotal > 0) and (I mod FLogEveryBatches = 0) ) then
      begin
        totalTimeSeconds := (Now() - startTime) * 24 * 60 * 60;
        if FVerbose then MessageProc
        (
          IntToStr((FGlobalHit + FGlobalMiss)*I + FCurrentEpoch*TrainingCnt) +
          ' Examples seen. Accuracy: ' + FloatToStrF(FTrainingAccuracy,ffFixed,6,4) +
          ' Error: ' + FloatToStrF(CurrentError,ffFixed,10,5) +
          ' Loss: ' + FloatToStrF(CurrentLoss,ffFixed,7,5) +
          ' Threads: ' + IntToStr(FThreadNum) +
          ' Forward time: ' + FloatToStrF(FNN.NNetForwardTime * 24 * 60 * 60,ffFixed,6,2)+'s' +
          ' Backward time: ' + FloatToStrF(FNN.NNetBackwardTime * 24 * 60 * 60,ffFixed,6,2)+'s'+
          ' Step time: ' + FloatToStrF(totalTimeSeconds,ffFixed,6,2) + 's'
        );

        startTime := Now();
      end;
      if Assigned(FOnAfterStep) then FOnAfterStep(Self);
      Inc(FCurrentStep);
      DispatchStepEnd(FCurrentStep);
    end;

    Inc(FCurrentEpoch);

    if not Assigned(FAvgWeights) then
    begin
      FAvgWeight.CopyWeights(FNN);
      if FAvgWeightEpochCount > 1
      then FAvgWeights := TNNetDataParallelism.Create(FNN, FAvgWeightEpochCount)
      else FAvgWeights := TNNetDataParallelism.Create(FNN, 1)
    end;

    if Not(FShouldQuit) and (Assigned(FGetValidationPair) or Assigned(FGetValidationProc)) then
    begin
      if FAvgWeightEpochCount > 1 then
      begin
        FAvgWeights.ReplaceAtIdxAndUpdateWeightAvg(FCurrentEpoch mod FAvgWeightEpochCount, FNN, FAvgWeight);
      end
      else
      begin
        FAvgWeight.CopyWeights(FNN);
      end;

      if (ValidationCnt > 0) and Not(FShouldQuit) then
      begin
        RunValidationBatch(ValidationCnt);

        if FGlobalTotal > 0 then
        begin
          ValidationRate  := FGlobalHit / FGlobalTotal;
          FValidationLoss  := FGlobalTotalLoss / FGlobalTotal;
          FValidationError := FGlobalErrorSum / FGlobalTotal;
          FValidationAccuracy := ValidationRate;
          if Assigned(FScheduler) then FScheduler.ReportMetric(FValidationError);
        end;
        DispatchEvaluate(FCurrentEpoch, FValidationLoss, FValidationAccuracy);

        if (FSaveBest = SaveBestAccuracy) then
        begin
          if (ValidationRate > ValidationRecord) then
          begin
            ValidationRecord := ValidationRate;
            FMessageProc('VALIDATION RECORD! Saving NN at '+fileName);
            FAvgWeight.SaveToFile(fileName);
          end;
        end;

        if (FSaveBest = SaveBestLoss) then
        begin
          if (FValidationLoss < ValidationRecord) then
          begin
            ValidationRecord := FValidationLoss;
            FMessageProc('VALIDATION RECORD! Saving NN at '+fileName);
            FAvgWeight.SaveToFile(fileName);
          end;
        end;

        if (FGlobalTotal > 0) and (FVerbose) then
        begin
          FMessageProc(
            'Epochs: ' + IntToStr(FCurrentEpoch) +
            ' Examples seen:' + IntToStr(FCurrentEpoch * TrainingCnt) +
            ' Validation Accuracy: ' + FloatToStrF(ValidationRate,ffFixed,6,4) +
            ' Validation Error: ' + FloatToStrF(FValidationError,ffFixed,6,4) +
            ' Validation Loss: ' + FloatToStrF(FValidationLoss,ffFixed,6,4) +
            ' Total time: ' + FloatToStrF(((Now() - globalStartTime)) * 24 * 60,ffFixed,6,2) +
            'min'
          );
        end;

        if (ValidationRate >= FTargetAccuracy) then
        begin
          FMessageProc('ValidationRate passed TargetAccuracy.');
          FShouldQuit := true;
          break;
        end;
      end;// Assigned(pGetValidationPair)

      if (FCurrentEpoch mod FThreadNN.Count = 0) and (FVerbose) then
      begin
        FThreadNN[0].DebugWeights();
      end;

      if (TestCnt > 0) and Not(FShouldQuit) and (Assigned(FGetTestPair) or Assigned(FGetTestProc)) then
      begin
        if ( (FCurrentEpoch mod 10 = 0) and (FCurrentEpoch > 0) ) then
        begin
          RunTest();
        end;
        if (TestRate >= FTargetAccuracy) then
        begin
          FMessageProc('TestRate passed TargetAccuracy.');
          FShouldQuit := true;
          break;
        end;
      end;
    end
    else if Not(FShouldQuit) then
    begin
      FMessageProc('Skipping Validation. Saving NN at '+fileName);
      FAvgWeight.SaveToFile(fileName);
    end;
    if ( (FCurrentEpoch mod 10 = 0) and (FCurrentEpoch > 0) ) then
    begin
        WriteLn
        (
          CSVFile,
          FCurrentEpoch,',',
          (AccuracyWithInertia/100):6:4,',',
          CurrentLoss:6:4,',',
          CurrentError:6:4,',',
          ValidationRate:6:4,',',
          FValidationLoss:6:4,',',
          FValidationError:6:4,',',
          FCurrentLearningRate:9:7,',',
          Round( (Now() - globalStartTime) * 24 * 60 * 60),',',
          TestRate:6:4,',',
          TestLoss:6:4,',',
          TestError:6:4
        );
    end
    else
    begin
        WriteLn
        (
          CSVFile,
          FCurrentEpoch,',',
          (AccuracyWithInertia/100):6:4,',',
          CurrentLoss:6:4,',',
          CurrentError:6:4,',',
          ValidationRate:6:4,',',
          FValidationLoss:6:4,',',
          FValidationError:6:4,',',
          FCurrentLearningRate:9:7,',',
          Round( (Now() - globalStartTime) * 24 * 60 * 60),',,,'
        );
    end;

    CloseCSV();
    AssignFile(CSVFile, FileNameCSV);
    Append(CSVFile);
    CSVFileOpen := true;

    MessageProc(
      'Epoch time: ' + FloatToStrF( totalTimeSeconds*(TrainingCnt/(FStepSize*FLogEveryBatches))/60,ffFixed,1,4)+' minutes.' +
      ' '+IntToStr(Epochs)+' epochs: ' + FloatToStrF( Epochs*totalTimeSeconds*(TrainingCnt/(FStepSize*FLogEveryBatches))/3600,ffFixed,1,4)+' hours.');

    MessageProc(
      'Epochs: '+IntToStr(FCurrentEpoch)+
      '. Working time: '+FloatToStrF(Round((Now() - globalStartTime)*2400)/100,ffFixed,4,2)+' hours.');

    if Assigned(FOnAfterEpoch) then FOnAfterEpoch(Self);
    DispatchEpochEnd(FCurrentEpoch);
  end;

  if TestBestAtEnd and
    (TestCnt > 0) and
    Not(FShouldQuit) and
    (Assigned(FGetTestPair) or Assigned(FGetTestProc)) then
  begin
    if FileExists(filename) then
    begin
      MessageProc('Loading '+filename+' for final test.');
      FAvgWeight.LoadFromFile(filename);
      RunTest();
      WriteLn
      (
        CSVFile,
        'FINAL TEST',',',
        '',',',
        '',',',
        '',',',
        '',',',
        '',',',
        '',',',
        '',',',
        Round( (Now() - globalStartTime) * 24 * 60 * 60),',',
        TestRate:6:4,',',
        TestLoss:6:4,',',
        TestError:6:4
      );
    end;
  end;

  if FLoadBestAdEnd and FileExists(filename) then
  begin
    MessageProc('Loading best performing results '+filename+'.');
    FNN.LoadFromFile(filename);
  end
  else
  begin
    // Final weights are the averaged weights.
    FNN.CopyWeights(FAvgWeight);
  end;

  CloseCSV();
  FMessageProc('Finished.');
  finally
    try
      CloseCSV();
    finally
      FreeMemory();
    end;
  end;
end;

procedure TNeuralDataLoadingFit.FitLoading(pNN: TNNet; TrainingCnt,
  ValidationCnt, TestCnt, pBatchSize, Epochs: integer; pGetTrainingProc,
  pGetValidationProc, pGetTestProc: TNNetGet2VolumesProc);
var
  vGetTrainingPair, vGetValidationPair, vGetTestPair: TNNetGetPairFn;
begin
  vGetTrainingPair := nil;
  vGetValidationPair := nil;
  vGetTestPair := nil;
  FGetTrainingProc := pGetTrainingProc;
  FGetValidationProc := pGetValidationProc;
  FGetTestProc := pGetTestProc;

  try
    FitLoading(pNN, TrainingCnt, ValidationCnt, TestCnt, pBatchSize, Epochs,
      vGetTrainingPair, vGetValidationPair, vGetTestPair);
  finally
    FGetTrainingProc := nil;
    FGetValidationProc := nil;
    FGetTestProc := nil;
  end;
end;

function TNeuralFit.FitTrainingPair(Idx: integer; ThreadId: integer): TNNetVolumePair;
var
  ElementIdx: integer;
begin
  ElementIdx := Random(FTrainingVolumes.Count);
  FitTrainingPair := FTrainingVolumes[ElementIdx];
end;

function TNeuralFit.FitValidationPair(Idx: integer; ThreadId: integer): TNNetVolumePair;
begin
  FitValidationPair := FValidationVolumes[Idx];
end;

function TNeuralFit.FitTestPair(Idx: integer; ThreadId: integer): TNNetVolumePair;
begin
  FitTestPair := FTestVolumes[Idx];
end;

constructor TNeuralFit.Create();
begin
  inherited Create();
  FInferHitFn := nil;
  FDataAugmentationFn := nil;
  FLossFn := nil;
  {$IFDEF FPC}
  FGetTrainingPair := @Self.FitTrainingPair;
  FGetValidationPair := @Self.FitTestPair;
  FGetTestPair := @Self.FitTestPair;
  {$ELSE}
  FGetTrainingPair := Self.FitTrainingPair;
  FGetValidationPair := Self.FitTestPair;
  FGetTestPair := Self.FitTestPair;
  {$ENDIF}
end;

destructor TNeuralFit.Destroy();
begin
  inherited Destroy();
end;

procedure TNeuralFit.Fit(pNN: TNNet; pTrainingVolumes, pValidationVolumes,
  pTestVolumes: TNNetVolumePairList; pBatchSize, Epochs: integer);
var
  TrainingCnt, ValidationCnt, TestCnt: integer;
begin
  TrainingCnt := 0;
  ValidationCnt := 0;
  TestCnt := 0;

  FTrainingVolumes := pTrainingVolumes;
  FValidationVolumes := pValidationVolumes;
  FTestVolumes := pTestVolumes;

  if Assigned(FTrainingVolumes) then TrainingCnt := FTrainingVolumes.Count;
  if Assigned(FValidationVolumes) then ValidationCnt := FValidationVolumes.Count;
  if Assigned(FTestVolumes) then TestCnt := FTestVolumes.Count;

  {$IFDEF FPC}
  FitLoading(pNN, TrainingCnt, ValidationCnt, TestCnt,
    pBatchSize, Epochs, @Self.FitTrainingPair,
    @Self.FitValidationPair, @Self.FitTestPair);
  {$ELSE}
  FitLoading(pNN, TrainingCnt, ValidationCnt, TestCnt,
    pBatchSize, Epochs, Self.FitTrainingPair,
    Self.FitValidationPair, Self.FitTestPair);
  {$ENDIF}
end;

procedure TNeuralDataLoadingFit.RunNNThread(index, threadnum: integer);
var
  BlockSize, BlockSizeRest: integer;
  LocalNN: TNNet;
  vInput: TNNetVolume;
  vInputCopy: TNNetVolume;
  pOutput, vOutput, vOutputError: TNNetVolume;
  I: integer;
  CurrentLoss, CurrentError: TNeuralFloat;
  LocalHit, LocalMiss: integer;
  LocalTotalLoss, LocalErrorSum: TNeuralFloat;
  LocalTrainingPair: TNNetVolumePair;
  {$IFDEF DEBUG}
  InitialWeightSum, FinalWeightSum: TNeuralFloat;
  InitialInertia, FinalInertia: TNeuralFloat;
  {$ENDIF}
  CropSizeX, CropSizeY: integer;
  DepthCnt, DepthM1: integer;
  LocalChannelShiftRate: TNeuralFloat;
begin
  vInput     := TNNetVolume.Create();
  pOutput    := TNNetVolume.Create();
  vOutput    := TNNetVolume.Create();
  vInputCopy := TNNetVolume.Create();
  vOutputError := TNNetVolume.Create();
  try
  LocalHit := 0;
  LocalMiss := 0;
  LocalTotalLoss := 0;
  LocalErrorSum := 0;

  BlockSize := FBatchSize div FThreadNum;
  BlockSizeRest := FBatchSize mod FThreadNum;

  if (Index < BlockSizeRest) then Inc(BlockSize);

  LocalNN := FThreadNN[Index];
  LocalNN.CopyWeights(FNN);
  LocalNN.ClearTime();
  LocalNN.ClearDeltas();
  LocalNN.EnableDropouts(true);
  {$IFDEF DEBUG}
  InitialWeightSum := LocalNN.GetWeightSum() + LocalNN.GetBiasSum();
  InitialInertia := LocalNN.GetInertiaSum();
  {$ENDIF}
  for I := 1 to BlockSize do
  begin
    if FShouldQuit then Break;

    if Assigned(FGetTrainingPair) then
    begin
      LocalTrainingPair := FGetTrainingPair(I, Index);
      vInput.Copy( LocalTrainingPair.I );
      vOutput.Copy( LocalTrainingPair.O );
      vInput.Tag := LocalTrainingPair.I.Tag;
      vOutput.Tag := LocalTrainingPair.O.Tag;
    end
    else
    begin
      FGetTrainingProc(I, Index, vInput, vOutput)
    end;

    if Assigned(FDataAugmentationFn) then
    begin
      FDataAugmentationFn(vInput, Index);
    end
    else if FDataAugmentation then
    begin
      if FHasImgCrop then
      begin
        vInputCopy.CopyCropping(vInput, random(FMaxCropSize), random(FMaxCropSize), vInput.SizeX-FMaxCropSize, vInput.SizeY-FMaxCropSize);
        vInput.Copy(vInputCopy);
      end
      else if FHasResizing then
      begin
        CropSizeX := random(FMaxCropSize + 1);
        CropSizeY := random(FMaxCropSize + 1);
        vInputCopy.CopyCropping(vInput, random(CropSizeX), random(CropSizeY), vInput.SizeX-CropSizeX, vInput.SizeY-CropSizeY);
        vInput.CopyResizing(vInputCopy, vInput.SizeX, vInput.SizeY);
      end;

      if FChannelShiftRate > 0 then
      begin
        DepthM1 := vInput.Depth - 1;
        for DepthCnt := 0 to DepthM1 do
        begin
          LocalChannelShiftRate := ((random(10000) - 5000) / 5000);
          LocalChannelShiftRate := 1 + (LocalChannelShiftRate * FChannelShiftRate);
          vInput.MulAtDepth(DepthCnt, LocalChannelShiftRate);
        end;
      end;

      if (vInput.Depth = 3) then
      begin
        if FHasMakeGray and (Random(1000) > 750) then
        begin
          vInput.MakeGray(FColorEncoding);
        end;
      end;

      if FHasFlipX and (Random(1000) > 500) then
      begin
        vInput.FlipX();
      end;

      if FHasFlipY and (Random(1000) > 500) then
      begin
        vInput.FlipY();
      end;
    end;

    LocalNN.Compute( vInput );
    LocalNN.GetOutput( pOutput );

    CurrentError := vOutput.SumDiff( pOutput );
    LocalErrorSum := LocalErrorSum + CurrentError;

    if (CurrentError > FMinBackpropagationError) or
      (
        (FCurrentTrainingError>0) and
        (CurrentError > FCurrentTrainingError*FMinBackpropagationErrorProportion)
      )
      then
    begin
      BackpropagateSample(LocalNN, vInput, vOutput, pOutput, vOutputError, Index);
    end;

    // Per-sample tripwire. A non-finite activation or gradient reaches the
    // output layer in all but pathological cases, and SumDiff then returns
    // NaN or an infinity, so this scalar test stands in for the full scan. The
    // batch-level scan after the loop catches the residue - a value a pooling
    // comparison dropped, or one confined to OutputError - and still runs
    // before any delta leaves this thread.
    if FNaNGuard and (IsNan(CurrentError) or IsInfinite(CurrentError)) then
    begin
      if NaNGuardTripped(LocalNN) then Break;
    end;

    CurrentLoss := 0;
    if Assigned(FLossFn) then
    begin
      CurrentLoss := FLossFn(vOutput, pOutput, Index);
    end;

    LocalTotalLoss := LocalTotalLoss + CurrentLoss;

    if Assigned(FInferHitFn) then
    begin
      if FInferHitFn(vOutput, pOutput, Index) then
      begin
        Inc(LocalHit);
      end
      else
      begin
        Inc(LocalMiss);
      end;
    end;
  end; // of for

  // Batch-level NaN guard: the expensive locating scan runs once per micro-batch
  // instead of once per sample, still ahead of every delta merge below.
  if FNaNGuard and Not(FShouldQuit) then NaNGuardTripped(LocalNN);

  // Full binary-tree delta reduction: the atomic increment publishes a
  // subtree's deltas and the atomic read acquires them.
  ReduceThreadDeltas(Index, LocalNN);
  {$IFDEF DEBUG}
  FinalWeightSum := LocalNN.GetWeightSum() + LocalNN.GetBiasSum();
  FinalInertia := LocalNN.GetInertiaSum();
  if InitialWeightSum <> FinalWeightSum then
  begin
    FErrorProc('Weights changed from '+FloatToStr(FinalWeightSum)+' to '+FloatToStr(FinalWeightSum));
  end;
  if FinalInertia <> FinalInertia then
  begin
    FErrorProc('Inertia changed from '+FloatToStr(InitialInertia)+' to '+FloatToStr(FinalInertia));
  end;
  {$ENDIF}
  {$IFDEF HASTHREADS}EnterCriticalSection(FCritSec);{$ENDIF}
  try
    FGlobalHit       := FGlobalHit  + LocalHit;
    FGlobalMiss      := FGlobalMiss + LocalMiss;
    FGlobalTotalLoss := FGlobalTotalLoss + LocalTotalLoss;
    FGlobalErrorSum  := FGlobalErrorSum  + LocalErrorSum;

    FNN.NNetForwardTime  := FNN.NNetForwardTime  + LocalNN.NNetForwardTime;
    FNN.NNetBackwardTime := FNN.NNetBackwardTime + LocalNN.NNetBackwardTime;
    // The tree above left the whole batch's deltas in thread 0, so only thread 0
    // still has anything to add to FNN - one full-parameter pass under the lock
    // instead of one per stride-4 thread.
    {$IFDEF Debug}
    if Index = 0 then FNN.SumDeltas(LocalNN);
    {$ELSE}
    if Index = 0 then FNN.SumDeltasNoChecks(LocalNN);
    {$ENDIF}
  finally
    {$IFDEF HASTHREADS}LeaveCriticalSection(FCritSec);{$ENDIF}
  end;
  finally
    vInputCopy.Free;
    vInput.Free;
    vOutput.Free;
    vOutputError.Free;
    pOutput.Free;
  end;
end;

procedure TNeuralDataLoadingFit.TestNNThread(index, threadnum: integer);
var
  BlockSize: integer;
  LocalNN: TNNet;
  vInput: TNNetVolume;
  pOutput, vOutput: TNNetVolume;
  vInputCopy: TNNetVolume;
  sumOutput: TNNetVolume;
  I: integer;
  StartPos, FinishPos, FinishPosM1: integer;
  LocalHit, LocalMiss: integer;
  LocalTotalLoss, LocalErrorSum: TNeuralFloat;
  LocalTestPair: TNNetVolumePair;
  TotalDiv: TNeuralFloat;
  HalfCrop: integer;
begin
  HalfCrop := FMaxCropSize shr 1;
  vInput     := TNNetVolume.Create();
  pOutput    := TNNetVolume.Create();
  vOutput    := TNNetVolume.Create();
  sumOutput  := TNNetVolume.Create();
  vInputCopy := TNNetVolume.Create();
  try
  LocalHit := 0;
  LocalMiss := 0;
  LocalTotalLoss := 0;
  LocalErrorSum := 0;

  BlockSize := (FTestSize div FThreadNum) {$IFDEF MakeQuick}div 10{$ENDIF};
  StartPos  := BlockSize * index;
  FinishPos := BlockSize * (index + 1);
  if index = FThreadNum - 1 then FinishPos := FTestSize;

  LocalNN := FThreadNN[Index];
  LocalNN.CopyWeights(FAvgWeight);
  LocalNN.EnableDropouts(false);
  FinishPosM1 := FinishPos - 1;
  for I := StartPos to FinishPosM1 do
  begin
    if FShouldQuit then Break;

    if Assigned(FLocalTestPair) then
    begin
      LocalTestPair := FLocalTestPair(I, Index);
      vInput.Copy(LocalTestPair.I);
      vOutput.Copy(LocalTestPair.O);
    end
    else
    begin
      FLocalTestProc(I, Index, vInput, vOutput);
    end;

    if FHasImgCrop then
    begin
      vInputCopy.CopyCropping(vInput, HalfCrop, HalfCrop, vInput.SizeX-FMaxCropSize, vInput.SizeY-FMaxCropSize);
      vInput.Copy(vInputCopy);
    end;

    LocalNN.Compute( vInput );
    LocalNN.GetOutput( pOutput );

    if FMultipleSamplesAtValidation then
    begin
      TotalDiv := 1;
      sumOutput.ReSize( pOutput );
      sumOutput.Copy( pOutput );

      if FHasFlipX then
      begin
        vInput.FlipX();
        TotalDiv := TotalDiv + 1;
        LocalNN.Compute( vInput );
        LocalNN.GetOutput( pOutput );
        sumOutput.Add( pOutput );
      end;

      if FHasFlipY then
      begin
        vInput.FlipY();
        TotalDiv := TotalDiv + 1;
        LocalNN.Compute( vInput );
        LocalNN.GetOutput( pOutput );
        sumOutput.Add( pOutput );
      end;

      if ((FMaxCropSize >= 2) and Not(FHasImgCrop)) then
      begin
        vInputCopy.CopyCropping(vInput, HalfCrop, HalfCrop, vInput.SizeX - FMaxCropSize, vInput.SizeY - FMaxCropSize);
        vInput.CopyResizing(vInputCopy, vInput.SizeX, vInput.SizeY);
        LocalNN.Compute( vInput );
        LocalNN.GetOutput( pOutput );
        sumOutput.Add( pOutput );
        TotalDiv := TotalDiv + 1;
      end;
      sumOutput.Divi(TotalDiv);

      pOutput.Copy(sumOutput);
    end;

    LocalErrorSum := LocalErrorSum + vOutput.SumDiff( pOutput );

    if Assigned(FInferHitFn) then
    begin
      if FInferHitFn(vOutput, pOutput, Index) then
      begin
        Inc(LocalHit);
      end
      else
      begin
        Inc(LocalMiss);
      end;
    end;

    if Assigned(FLossFn)
      then LocalTotalLoss := LocalTotalLoss + FLossFn(vOutput, pOutput, Index);
  end; // of for

  {$IFDEF HASTHREADS}EnterCriticalSection(FCritSec);{$ENDIF}
  try
    FGlobalHit       := FGlobalHit + LocalHit;
    FGlobalMiss      := FGlobalMiss + LocalMiss;
    FGlobalTotalLoss := FGlobalTotalLoss + LocalTotalLoss;
    FGlobalErrorSum  := FGlobalErrorSum + LocalErrorSum;
  finally
    {$IFDEF HASTHREADS}LeaveCriticalSection(FCritSec);{$ENDIF}
  end;

  finally
    vInputCopy.Free;
    sumOutput.Free;
    vInput.Free;
    vOutput.Free;
    pOutput.Free;
  end;
end;

procedure TNeuralDataLoadingFit.AllocateMemory(pNN: TNNet;
  pBatchSize: integer; pGetTrainingPair,
  pGetValidationPair, pGetTestPair: TNNetGetPairFn);
begin
  FRunning := true;
  FShouldQuit := false;
  FNN := pNN;
  FGetTrainingPair := pGetTrainingPair;
  FGetValidationPair := pGetValidationPair;
  FGetTestPair := pGetTestPair;
  {$IFNDEF HASTHREADS}
  FMaxThreadNum := 1;
  {$ENDIF}
  FCurrentEpoch := FInitialEpoch;
  FCurrentLearningRate := FInitialLearningRate;
  FThreadNum := Min(FMaxThreadNum, FDefaultThreadCount);
  FBatchSize := pBatchSize;
  if FBatchSize >= FThreadNum then
  begin
    FBatchSize := (FBatchSize div FThreadNum) * FThreadNum;
  end
  else if FBatchSize > 0 then
  begin
    FThreadNum := FBatchSize;
  end
  else
  begin
    FErrorProc('Batch size has to be bigger than zero.');
    FRunning := false;
    exit;
  end;

  if Not(Assigned(FGetTrainingPair)) and Not(Assigned(FGetTrainingProc)) then
  begin
    FErrorProc('Training function hasn''t been defined.');
    exit;
  end;
  FProcs := TNeuralThreadList.Create(FThreadNum);
  FStepSize := FBatchSize;
  if Assigned(FThreadNN) then FThreadNN.Free;
  FMessageProc('Allocating memory for ' + IntToStr(FThreadNum) + ' threads.');
  FThreadNN := TNNetDataParallelism.Create(FNN, FThreadNum);
  FMessageProc('Memory allocated.');
  {$IFDEF OpenCL}
  if (FPlatformId <> nil) and (FDeviceId <> nil) then
    FThreadNN.EnableOpenCL(FPlatformId, FDeviceId);
  {$ENDIF}
  SetLength(FFinishedThread, FThreadNum);
  FAvgWeights := nil;
  FAvgWeight := FNN.Clone();
  FThreadNN.SetLearningRate(FCurrentLearningRate, FInertia);
  FThreadNN.SetBatchUpdate(true);
  // in batch update mode, threaded NN should not apply L2 (L2 is applied in the main thread).
  FThreadNN.SetL2Decay(0);

  FNN.SetL2Decay(FL2Decay);
  FNN.SetLearningRate(FCurrentLearningRate, FInertia);
  ApplyParamGroupLearningRate();
end;

procedure TNeuralDataLoadingFit.AllocateMemory(pNN: TNNet; pBatchSize: integer;
  pGetTrainingProc, pGetValidationProc,
  pGetTestProc: TNNetGet2VolumesProc);
var
  vGetTrainingPair, vGetValidationPair, vGetTestPair: TNNetGetPairFn;
begin
  vGetTrainingPair := nil;
  vGetValidationPair := nil;
  vGetTestPair := nil;
  FGetTrainingProc := pGetTrainingProc;
  FGetValidationProc := pGetValidationProc;
  FGetTestProc := pGetTestProc;
  AllocateMemory(pNN, pBatchSize, vGetTrainingPair, vGetValidationPair, vGetTestPair);
end;

procedure TNeuralDataLoadingFit.FreeMemory();
begin
  FreeAndNil(FProcs);
  FGetTrainingPair := nil;
  FGetValidationPair := nil;
  FGetTestPair := nil;
  FreeAndNil(FAvgWeight);
  if Assigned(FAvgWeights) then FreeAndNil(FAvgWeights);
  FreeAndNil(FThreadNN);
  FRunning := false;
end;

procedure TNeuralDataLoadingFit.RunTrainingBatch();
begin
  RunAccumulatedTrainingBatch({$IFDEF FPC}@RunNNThread{$ELSE}RunNNThread{$ENDIF});
end;

procedure TNeuralDataLoadingFit.RunValidationBatch(ValidationSize: integer);
begin
  FGlobalHit       := 0;
  FGlobalMiss      := 0;
  FGlobalTotalLoss := 0;
  FGlobalErrorSum  := 0;
  FTestSize        := ValidationSize;
  FLocalTestPair   := FGetValidationPair;
  FLocalTestProc   := FGetValidationProc;
  FMessageProc('Starting Validation.');
  RunWorkers({$IFDEF FPC}@TestNNThread{$ELSE}TestNNThread{$ENDIF});
  FGlobalTotal := (FGlobalHit + FGlobalMiss);
end;

procedure TNeuralDataLoadingFit.RunTestBatch(TestSize: integer);
begin
  FGlobalHit       := 0;
  FGlobalMiss      := 0;
  FGlobalTotalLoss := 0;
  FGlobalErrorSum  := 0;
  FTestSize        := TestSize;
  FLocalTestPair   := FGetTestPair;
  FLocalTestProc   := FGetTestProc;
  FMessageProc('Starting Testing.');
  RunWorkers({$IFDEF FPC}@TestNNThread{$ELSE}TestNNThread{$ENDIF});
  FGlobalTotal := (FGlobalHit + FGlobalMiss);
end;

procedure TNeuralDataLoadingFit.EnableMonopolarHitComparison();
begin
  FInferHitFn := {$IFDEF FPC}@{$ENDIF}MonopolarCompare;
end;

procedure TNeuralDataLoadingFit.EnableBipolarHitComparison();
begin
  FInferHitFn := {$IFDEF FPC}@{$ENDIF}BipolarCompare;
end;

procedure TNeuralDataLoadingFit.EnableBipolar99HitComparison();
begin
  FInferHitFn := {$IFDEF FPC}@{$ENDIF}BipolarCompare99;
end;

procedure TNeuralDataLoadingFit.EnableClassComparison();
begin
  FInferHitFn := {$IFDEF FPC}@{$ENDIF}ClassCompare;
end;

procedure TNeuralDataLoadingFit.EnableMultiClassComparison();
begin
  FInferHitFn := {$IFDEF FPC}@{$ENDIF}MultiClassCompare;
end;

procedure TNeuralDataLoadingFit.EnableClassComparisonInFirstPixel();
begin
  FInferHitFn := {$IFDEF FPC}@{$ENDIF}ClassCompareOnFirstPixel;
end;

procedure TNeuralDataLoadingFit.EnableClassComparisonInLastPixel();
begin
  FInferHitFn := {$IFDEF FPC}@{$ENDIF}ClassCompareOnLastPixel;
end;

procedure TNeuralDataLoadingFit.EnableRegressionComparison();
begin
  FInferHitFn := {$IFDEF FPC}@{$ENDIF}RegressionCompare;
end;

procedure TNeuralDataLoadingFit.EnableRegressionComparisonWide();
begin
  FInferHitFn := {$IFDEF FPC}@{$ENDIF}RegressionCompareWide;
end;

procedure TNeuralDataLoadingFit.EnableDefaultLoss();
begin
  FLossFn := {$IFDEF FPC}@{$ENDIF}DefaultLossFn;
end;

procedure TNeuralDataLoadingFit.EnableMultiClassLoss;
begin
  FLossFn := {$IFDEF FPC}@{$ENDIF}MultiClassLossFn;
end;

procedure TNeuralDataLoadingFit.EnableDefaultLossInFirstPixel();
begin
  FLossFn := {$IFDEF FPC}@{$ENDIF}DefaultLossInFirstPixelFn;
end;

procedure TNeuralDataLoadingFit.EnableDefaultLossInLastPixel();
begin
  FLossFn := {$IFDEF FPC}@{$ENDIF}DefaultLossInLastPixelFn;
end;

procedure TNeuralDataLoadingFit.EnableDefaultImageTreatment();
begin
  inherited EnableDefaultImageTreatment();
  EnableClassComparison();
  EnableDefaultLoss();
end;

{ TNeuralOptimizer }

procedure TNeuralOptimizer.ReSet;
begin
  // This method may be implemented in descending classes.
end;

procedure TNeuralOptimizer.SetNN(pNN: TNNet; pFit: TNeuralFitBase);
begin
  FNN := pNN;
  FFit := pFit;
  FMessageProc := pFit.MessageProc;
  FErrorProc := pFit.ErrorProc;
end;

procedure TNeuralOptimizer.ForceDeltaLimists();
var
  MaxDelta: TNeuralFloat;
begin
  if FFit.ClipValue > 0 then
    FNN.ClipWeightGradientsToValue(FFit.ClipValue);
  if FFit.ClipNorm > 0 then
  begin
    FNN.NormalizeNormPerLayer(FFit.ClipNorm);
  end else if FFit.FClipDelta > 0 then
  begin
    //MaxDelta := FNN.ForceMaxAbsoluteDelta(FFit.FClipDelta);
    MaxDelta := FNN.NormalizeMinMaxAbsoluteDeltaPerLayer(0, FFit.FClipDelta);
  end
  else
  begin
    //FNN.NormalizeMaxAbsoluteDeltaPerNeuron(FCurrentLearningRate);
    //MaxDelta := FNN.NormalizeMinMaxAbsoluteDeltaPerLayer(FCurrentLearningRate, FCurrentLearningRate);
    MaxDelta := FNN.NormalizeMaxAbsoluteDelta();
    if MaxDelta < 1 then
    begin
      MessageProc('Deltas have been multiplied by: '+FloatToStr(MaxDelta)+'.'+
        ' Max delta on layer: '+IntToStr(FNN.MaxDeltaLayer)+' - '+
        FNN.Layers[FNN.MaxDeltaLayer].ClassName+'.');
    end;
  end;
end;

{ TNeuralOptimizerSGD }

procedure TNeuralOptimizerSGD.Reset();
begin
  inherited Reset;
  FNN.ClearInertia();
end;

procedure TNeuralOptimizerSGD.Optimize();
begin
  ForceDeltaLimists();
  FNN.UpdateWeights();
end;

{ TNeuralOptimizerAdam }

constructor TNeuralOptimizerAdam.Create(Beta1: TNeuralFloat;
  Beta2: TNeuralFloat; Epsilon: TNeuralFloat);
begin
  inherited Create();
  FBeta1 := Beta1;
  FBeta2 := Beta2;
  FEpsilon := Epsilon;
  FAdamInitialized := false;
end;

function TNeuralOptimizerAdam.InitAdam(Beta1, Beta2, Epsilon: TNeuralFloat
  ): TNNetLayer;
var
  LayerCnt, LastLayerIdx: integer;
begin
  LastLayerIdx := FNN.GetLastLayerIdx();
  for LayerCnt := 0 to LastLayerIdx do
  begin
    FNN.Layers[LayerCnt].InitAdam(Beta1, Beta2, Epsilon);
  end;
  Result := FNN.GetLastLayer();
end;

procedure TNeuralOptimizerAdam.Optimize();
begin
  if not(FAdamInitialized) then
  begin
    ReSet();
    FAdamInitialized := true;
  end;
  FNN.CalcAdamDelta();
  ForceDeltaLimists();
  FNN.UpdateWeightsAdam();
  //FNN.ForceMaxWeightNorm(10);
end;

procedure TNeuralOptimizerAdam.ReSet;
begin
  inherited ReSet;
  InitAdam(FBeta1, FBeta2, FEpsilon);
end;

{ TNeuralOptimizerAdamW }

constructor TNeuralOptimizerAdamW.Create(Beta1: TNeuralFloat;
  Beta2: TNeuralFloat; Epsilon: TNeuralFloat; WeightDecay: TNeuralFloat);
begin
  inherited Create(Beta1, Beta2, Epsilon);
  FWeightDecay := WeightDecay;
end;

procedure TNeuralOptimizerAdamW.Optimize();
begin
  // Exactly the plain Adam step...
  inherited Optimize();
  // ...followed by the decoupled weight decay step. The decay is applied
  // directly to the weights (scaled by the current learning rate, as in the
  // original AdamW schedule) and never enters the Adam moment estimates.
  if FWeightDecay > 0 then
  begin
    FNN.ApplyDecoupledWeightDecay(FFit.CurrentLearningRate * FWeightDecay);
  end;
end;

{ TNeuralOptimizerLion }

constructor TNeuralOptimizerLion.Create(Beta1: TNeuralFloat;
  Beta2: TNeuralFloat; WeightDecay: TNeuralFloat);
begin
  inherited Create();
  FBeta1 := Beta1;
  FBeta2 := Beta2;
  FWeightDecay := WeightDecay;
  FInitialized := false;
end;

procedure TNeuralOptimizerLion.ReSet();
begin
  inherited ReSet;
  // Lion keeps a SINGLE momentum buffer (FBackInertia). ClearInertia zeros it;
  // the Adam second-moment buffer is left at its tiny (1,1,1) size, so Lion
  // really does use half of Adam's optimizer state.
  FNN.ClearInertia();
end;

procedure TNeuralOptimizerLion.Optimize();
begin
  if not(FInitialized) then
  begin
    ReSet();
    FInitialized := true;
  end;
  // Compute the sign-based Lion increment into every neuron's delta...
  FNN.CalcLionDelta(FFit.CurrentLearningRate, FBeta1, FBeta2);
  ForceDeltaLimists();
  // ...and apply it (UpdateWeightsAdam simply adds the precomputed delta).
  FNN.UpdateWeightsAdam();
  // Decoupled (AdamW-style) weight decay: skips biases/norm layers.
  if FWeightDecay > 0 then
    FNN.ApplyDecoupledWeightDecay(FFit.CurrentLearningRate * FWeightDecay);
end;

{ TNeuralOptimizerAdafactor }

constructor TNeuralOptimizerAdafactor.Create(Beta2: TNeuralFloat;
  Epsilon: TNeuralFloat; Eps1: TNeuralFloat);
begin
  inherited Create();
  FBeta2 := Beta2;
  FEpsilon := Epsilon;
  FEps1 := Eps1;
  FInitialized := false;
end;

procedure TNeuralOptimizerAdafactor.ReSet();
begin
  inherited ReSet;
  // Allocate the FACTORED second-moment state (row + column vectors) instead
  // of Adam's full per-element second moment.
  FNN.InitAdafactor();
end;

procedure TNeuralOptimizerAdafactor.Optimize();
begin
  if not(FInitialized) then
  begin
    ReSet();
    FInitialized := true;
  end;
  FNN.CalcAdafactorDelta(FBeta2, FEpsilon, FEps1);
  ForceDeltaLimists();
  FNN.UpdateWeightsAdam();
end;

{ TNeuralOptimizerMuon }

constructor TNeuralOptimizerMuon.Create(Momentum: TNeuralFloat; NSIters: integer);
begin
  inherited Create();
  FMomentum := Momentum;
  FNSIters := NSIters;
  FInitialized := false;
end;

procedure TNeuralOptimizerMuon.ReSet();
begin
  inherited ReSet;
  // Muon keeps a SINGLE momentum buffer (FBackInertia, like Lion). ClearInertia
  // zeros it; the Adam second-moment buffer is left at its tiny default size.
  FNN.ClearInertia();
end;

procedure TNeuralOptimizerMuon.Optimize();
begin
  if not(FInitialized) then
  begin
    ReSet();
    FInitialized := true;
  end;
  // Compute the orthogonalized-momentum increment into every neuron's delta...
  FNN.CalcMuonDelta(FMomentum, FNSIters);
  ForceDeltaLimists();
  // ...and apply it (UpdateWeightsAdam simply adds the precomputed delta).
  FNN.UpdateWeightsAdam();
end;

{ TNeuralFitBase }
procedure TNeuralFitBase.ClearFinishedThread();
var
  I: integer;
  HighSlot: integer;
begin
  HighSlot := Length(FFinishedThread) - 1;
  for I := 0 to HighSlot do FFinishedThread[I] := 0;
end;

procedure TNeuralFitBase.RunAccumulatedTrainingBatch(pRunThread: TNeuralProc);
var
  AccStep, MaxAccStep: integer;
begin
  // Reset the global hit/loss/error accumulators ONCE per optimizer step. When
  // FAccumulationSteps = N > 1 they keep accumulating across all N micro-batches
  // so the reported loss/accuracy match a true N*BatchSize batch.
  FGlobalHit       := 0;
  FGlobalMiss      := 0;
  FGlobalTotalLoss := 0;
  FGlobalErrorSum  := 0;
  // FNN's per-neuron deltas are zero on entry (the previous Optimize() cleared
  // them via UpdateWeights). Each micro-batch's threads SUM their deltas into
  // FNN without clearing it, so deltas accumulate across the whole group; the
  // single Optimize() below applies the summed delta exactly once.
  MaxAccStep := FAccumulationSteps - 1;
  for AccStep := 0 to MaxAccStep do
  begin
    FCurrentAccumulationStep := AccStep;
    if FShouldQuit then break;
    ClearFinishedThread();
    FNN.ClearTime();
    FNN.RefreshDropoutMask();
    try
      RunWorkers(pRunThread);
    except
      // The step is dropped: no partial batch may reach a later Optimize().
      FNN.ClearDeltas();
      raise;
    end;
  end;
  FCurrentAccumulationStep := 0;
  Optimize();
end;

procedure TNeuralFitBase.RunWorkers(pWorkerProc: TNeuralProc);
var
  WasQuitting: boolean;
begin
  WasQuitting := FShouldQuit;
  try
    {$IFDEF HASTHREADS}
    FWorkerProc := pWorkerProc;
    FProcs.StartProc({$IFDEF FPC}@RunWorkerOrQuit{$ELSE}RunWorkerOrQuit{$ENDIF});
    {$ELSE}
    pWorkerProc(0, 1);
    {$ENDIF}
  except
    // Every worker has ended: the flag was only needed while others waited.
    FShouldQuit := WasQuitting;
    raise;
  end;
end;

procedure TNeuralFitBase.RunWorkerOrQuit(index, threadnum: integer);
begin
  try
    FWorkerProc(index, threadnum);
  except
    FShouldQuit := true;
    raise;
  end;
end;

constructor TNeuralFitBase.Create();
begin
  inherited Create();
  {$IFDEF OpenCL}
  DisableOpenCL();
  {$ENDIF}
  {$IFDEF HASTHREADS}
  FMaxThreadNum := NeuralDefaultThreadCount();
    //{$IFDEF OpenCL}
    // This optimization works very well on some systems but not all :-(
    // This optimization fails on google colab.
    //if FMaxThreadNum <=8 then
    //FMaxThreadNum := ProcThreadPool.MaxThreadCount * 2;
    //{$ENDIF}
  NeuralInitCriticalSection(FCritSec);
  {$ELSE}
  FMaxThreadNum := 1;
  {$ENDIF}
  FDefaultThreadCount := FMaxThreadNum;
  FDataAugmentation := true;
  FMultipleSamplesAtValidation := true;
  FVerbose := true;
  FStaircaseEpochs := 1;
  FStepSize := 1;
  FAvgWeightEpochCount := 10;
  FLearningRateDecay := 0.01;
  FInitialLearningRate := 0.001;
  FCyclicalLearningRateLen := 0; // not cyclical by default.
  FInitialEpoch := 0;
  FMinBackpropagationError := 0;
  FMinBackpropagationErrorProportion := 0.25;
  FLabelSmoothing := 0;
  FInertia := 0.9;
  FClipDelta := 0.0;
  FClipNorm := 1.0;
  FClipValue := 0.0;
  FNaNGuard := false;
  FFileNameBase := 'autosave';
  FL2Decay := 0.0000001;
  FTargetAccuracy := 1;
  FCustomLearningRateScheduleFn := nil;
  FCustomLearningRateScheduleObjFn := nil;
  FOnAfterStep := nil;
  FOutputErrorFn := nil;
  FOnAfterEpoch := nil;
  FOnStart := nil;
  FTrainingAccuracy := 0;
  FValidationAccuracy := 0;
  FTestAccuracy := 0;
  FRunning := false;
  FShouldQuit := false;
  FCurrentEpoch := 0;
  FCurrentStep := 0;
  FLoadBestAdEnd := True;
  FTestBestAtEnd := True;
  FLogEveryBatches := 10;
  FOptimizer := nil;
  FOptimizerOwned := false;
  FSaveBest := SaveBestAccuracy;
  FAccumulationSteps := 1;
  FCurrentAccumulationStep := 0;
  FEnableEMA := false;
  FEMADecay := 0.999;
  FEMA := nil;
  FEMASwapped := false;
  FEMASaved := nil;
  FExcludeBiasAndNormFromWeightDecay := false;
  FNormAndBiasLearningRateMul := 1.0;
  FCallbacks := nil;
  FOwnsCallbacks := false;
end;

procedure TNeuralFitBase.AddCallback(pCallback: TNeuralFitCallback);
begin
  if not Assigned(pCallback) then exit;
  if not Assigned(FCallbacks) then FCallbacks := TList.Create();
  FCallbacks.Add(pCallback);
end;

function TNeuralFitBase.CallbackCount(): integer;
begin
  if Assigned(FCallbacks)
  then Result := FCallbacks.Count
  else Result := 0;
end;

procedure TNeuralFitBase.DispatchEpochBegin(Epoch: integer);
var
  I: integer;
  CallbackCntM1: integer;
begin
  if not Assigned(FCallbacks) then exit;
  CallbackCntM1 := FCallbacks.Count - 1;
  for I := 0 to CallbackCntM1 do
    TNeuralFitCallback(FCallbacks[I]).OnEpochBegin(Self, Epoch);
end;

procedure TNeuralFitBase.DispatchEpochEnd(Epoch: integer);
var
  I: integer;
  CallbackCntM1: integer;
begin
  if not Assigned(FCallbacks) then exit;
  CallbackCntM1 := FCallbacks.Count - 1;
  for I := 0 to CallbackCntM1 do
    TNeuralFitCallback(FCallbacks[I]).OnEpochEnd(Self, Epoch);
end;

procedure TNeuralFitBase.DispatchStepEnd(GlobalStep: integer);
var
  I: integer;
  CallbackCntM1: integer;
begin
  if not Assigned(FCallbacks) then exit;
  CallbackCntM1 := FCallbacks.Count - 1;
  for I := 0 to CallbackCntM1 do
    TNeuralFitCallback(FCallbacks[I]).OnStepEnd(Self, GlobalStep);
end;

procedure TNeuralFitBase.DispatchEvaluate(Epoch: integer;
  ValLoss, ValAcc: TNeuralFloat);
var
  I: integer;
  CallbackCntM1: integer;
begin
  if not Assigned(FCallbacks) then exit;
  CallbackCntM1 := FCallbacks.Count - 1;
  for I := 0 to CallbackCntM1 do
    TNeuralFitCallback(FCallbacks[I]).OnEvaluate(Self, Epoch, ValLoss, ValAcc);
end;

procedure TNeuralFitBase.ReduceThreadDeltas(Index: integer; LocalNN: TNNet);
var
  Stride, Level, Partner: integer;
begin
  // FFinishedThread[T] counts the phases thread T has published, and is zeroed
  // on the main thread before the workers start. The first increment means "my
  // own deltas are final"; the increment at the end of level L means "I have
  // merged my whole subtree up to stride 2^(L-1)".
  //
  // A thread merging a partner at level L needs that partner to have finished
  // levels 1..L-1, which is exactly a published count of L or more. Counting
  // levels rather than testing for non-zero is what makes this correct for a
  // thread count that is not a power of two: a thread whose partner slot is off
  // the end of the array performs no merge but still publishes its level, so
  // the count a waiter needs never depends on how many partners happened to
  // exist. A thread is absorbed at the first level whose stride it is not
  // aligned to; it stops publishing there, which is precisely the level at
  // which its own waiter reads it.
  NeuralAtomicIncrement(FFinishedThread[Index]);
  Stride := 1;
  Level := 1;
  while (Stride < FThreadNum) and Not(FShouldQuit) do
  begin
    // Not aligned to this level's stride: this thread has just been merged
    // into Index - Stride and takes no further part.
    if (Index and (Stride * 2 - 1)) <> 0 then Break;
    Partner := Index + Stride;
    if Partner < FThreadNum then
    begin
      while (NeuralAtomicRead(FFinishedThread[Partner]) < Level) and
        Not(FShouldQuit) do NeuralPause;
      if FShouldQuit then Break;
      LocalNN.SumDeltasNoChecks(FThreadNN[Partner]);
    end;
    NeuralAtomicIncrement(FFinishedThread[Index]);
    Inc(Level);
    Stride := Stride * 2;
  end;
end;

procedure TNeuralFitBase.BackpropagateSample(pNN: TNNet; pInput, pExpected,
  pFound, pOutputError: TNNetVolume; ThreadId: integer);
begin
  if Assigned(FOutputErrorFn) then
  begin
    pOutputError.Copy(pFound);
    pOutputError.Sub(pExpected);
    FOutputErrorFn(pInput, pExpected, pFound, pOutputError, ThreadId);
    pNN.BackpropagateFromOutputError(pOutputError);
  end
  else pNN.Backpropagate(pExpected);
end;

function TNeuralFitBase.NaNGuardTripped(pNN: TNNet): boolean;
var
  LayerIdx: integer;
begin
  LayerIdx := pNN.FirstLayerWithNonFinite();
  Result := LayerIdx >= 0;
  if Result then
  begin
    FErrorProc('NaNGuard: non-finite (NaN/Inf) value detected on layer '+
      IntToStr(LayerIdx)+' - '+pNN.Layers[LayerIdx].ClassName+
      '. Aborting training.');
    FShouldQuit := true;
  end;
end;

procedure TNeuralFitBase.SetAccumulationSteps(Value: integer);
begin
  if Value < 1 then Value := 1;
  FAccumulationSteps := Value;
end;

destructor TNeuralFitBase.Destroy();
begin
  if FOptimizerOwned and Assigned(FOptimizer) then FOptimizer.Free;
  // If training ended mid-swap, put the live weights back before tearing down.
  if FEMASwapped then RestoreLiveWeights();
  if Assigned(FEMA) then FreeAndNil(FEMA);
  if Assigned(FEMASaved) then FreeAndNil(FEMASaved);
  if Assigned(FCallbacks) then
  begin
    if FOwnsCallbacks then
      while FCallbacks.Count > 0 do
      begin
        TNeuralFitCallback(FCallbacks[FCallbacks.Count - 1]).Free;
        FCallbacks.Delete(FCallbacks.Count - 1);
      end;
    FreeAndNil(FCallbacks);
  end;
  {$IFDEF HASTHREADS}
  NeuralDoneCriticalSection(FCritSec);
  {$ENDIF}
  SetLength(FFinishedThread, 0);
  inherited Destroy();
end;

{ TNeuralFitCallback }

procedure TNeuralFitCallback.OnEpochBegin(Sender: TNeuralFitBase; Epoch: integer);
begin
  // no-op
end;

procedure TNeuralFitCallback.OnEpochEnd(Sender: TNeuralFitBase; Epoch: integer);
begin
  // no-op
end;

procedure TNeuralFitCallback.OnStepEnd(Sender: TNeuralFitBase; GlobalStep: integer);
begin
  // no-op
end;

procedure TNeuralFitCallback.OnEvaluate(Sender: TNeuralFitBase; Epoch: integer;
  ValLoss, ValAcc: TNeuralFloat);
begin
  // no-op
end;

{ TNeuralFitEarlyStopping }

constructor TNeuralFitEarlyStopping.Create(pPatience: integer;
  pMinDelta: TNeuralFloat);
begin
  inherited Create();
  FPatience := pPatience;
  FMinDelta := pMinDelta;
  Reset();
end;

procedure TNeuralFitEarlyStopping.Reset();
begin
  FBestLoss := 0;
  FWaitCount := 0;
  FHasBest := false;
  FStopped := false;
end;

procedure TNeuralFitEarlyStopping.OnEvaluate(Sender: TNeuralFitBase;
  Epoch: integer; ValLoss, ValAcc: TNeuralFloat);
begin
  if FStopped then exit;
  if (not FHasBest) or (ValLoss < FBestLoss - FMinDelta) then
  begin
    // Improvement (or first measurement): reset the patience counter.
    FBestLoss := ValLoss;
    FHasBest := true;
    FWaitCount := 0;
  end
  else
  begin
    Inc(FWaitCount);
    if (FPatience > 0) and (FWaitCount >= FPatience) then
    begin
      FStopped := true;
      if Assigned(Sender) then
      begin
        if Sender.Verbose then
          Sender.MessageProc('Early stopping: validation loss did not improve for '
            + IntToStr(FWaitCount) + ' evaluations.');
        Sender.ShouldQuit := true;
      end;
    end;
  end;
end;

{ TNeuralFitSWA }

constructor TNeuralFitSWA.Create(pStartEpoch: integer;
  pSnapshotEveryEpochs: integer);
begin
  inherited Create();
  FStartEpoch := pStartEpoch;
  if pSnapshotEveryEpochs < 1 then pSnapshotEveryEpochs := 1;
  FSnapshotEveryEpochs := pSnapshotEveryEpochs;
  FSWA := nil;
  FSaved := nil;
  FSwapped := false;
  FLastNN := nil;
end;

destructor TNeuralFitSWA.Destroy();
begin
  if Assigned(FSWA) then FreeAndNil(FSWA);
  if Assigned(FSaved) then FreeAndNil(FSaved);
  inherited Destroy();
end;

procedure TNeuralFitSWA.Reset();
begin
  // Drop any active swap and the accumulated mean.
  FSwapped := false;
  if Assigned(FSWA) then FSWA.Reset();
end;

procedure TNeuralFitSWA.OnEpochEnd(Sender: TNeuralFitBase; Epoch: integer);
begin
  if not Assigned(Sender) then exit;
  if not Assigned(Sender.NN) then exit;
  // Only snapshot inside the averaging window: from StartEpoch onward, every
  // SnapshotEveryEpochs-th epoch (counting from StartEpoch). Epoch is 1-based.
  if Epoch < FStartEpoch then exit;
  if ((Epoch - FStartEpoch) mod FSnapshotEveryEpochs) <> 0 then exit;
  // Lazily create the wrapper against the live net. The wrapper clones the
  // net (constructing layers whose initializers draw from the global RNG, then
  // overwriting them via CopyWeights) - exactly the bounded RNG perturbation
  // already documented for the EMA wiring; the optimization MATH is untouched
  // because SWA never writes the live weights or deltas during training.
  if (not Assigned(FSWA)) or (FLastNN <> Sender.NN) then
  begin
    if Assigned(FSWA) then FreeAndNil(FSWA);
    FSWA := TNNetSWAWrapper.Create(Sender.NN);
    FLastNN := Sender.NN;
  end;
  // Fold the current live weights into the equal-weight running mean.
  FSWA.Accumulate();
end;

function TNeuralFitSWA.ApplySWAWeights(pNN: TNNet): boolean;
begin
  Result := false;
  if (not Assigned(FSWA)) or (FSWA.Count = 0) or (not Assigned(pNN)) then exit;
  if FSwapped then exit; // already swapped; ignore nested calls
  // Stash the live training weights, then copy the SWA shadow into the net.
  if not Assigned(FSaved)
    then FSaved := pNN.Clone()
    else FSaved.CopyWeights(pNN);
  FSWA.CopyShadowTo(pNN);
  FSwapped := true;
  Result := true;
end;

procedure TNeuralFitSWA.RestoreLiveWeights(pNN: TNNet);
begin
  if not FSwapped then exit;
  if Assigned(FSaved) and Assigned(pNN) then pNN.CopyWeights(FSaved);
  FSwapped := false;
end;

function TNeuralFitSWA.SWAShadowNet(): TNNet;
begin
  if Assigned(FSWA)
    then Result := FSWA.ShadowNet()
    else Result := nil;
end;

function TNeuralFitSWA.SnapshotCount(): integer;
begin
  if Assigned(FSWA)
    then Result := FSWA.Count
    else Result := 0;
end;

procedure TNeuralFitBase.WaitUntilFinished;
begin
  FShouldQuit := true;
  while FRunning do
  begin
    Sleep(1);
  end;
end;

procedure TNeuralFitBase.ApplyLabelSmoothing(TargetVolume: TNNetVolume);
begin
  // With FLabelSmoothing = 0, the target volume is not touched at all so
  // the produced targets are bit-for-bit identical to the unsmoothed path.
  if (FLabelSmoothing > 0) and (TargetVolume.Size > 0) then
  begin
    TargetVolume.Mul(1 - FLabelSmoothing);
    TargetVolume.Add(FLabelSmoothing / TargetVolume.Size);
  end;
end;

{$IFDEF OpenCL}
procedure TNeuralFitBase.DisableOpenCL();
begin
  FPlatformId := nil;
  FDeviceId := nil;
end;

procedure TNeuralFitBase.EnableOpenCL(platform_id: cl_platform_id;
  device_id: cl_device_id);
begin
  FPlatformId := platform_id;
  FDeviceId := device_id;
end;
{$ENDIF}

procedure TNeuralFitBase.CheckLearningRate(iEpochCount: integer);
var
  iStairCount: integer;
  fNewLearningRate: single;
begin
  if FCyclicalLearningRateLen > 0 then
  begin
    iEpochCount := iEpochCount mod FCyclicalLearningRateLen;
  end;
  if (FLearningRateDecay >= 0.5) and (FLearningRateDecay <= 1) then
  begin
    // This is a hack for backward compatibility. Weight decays should be
    // expressed with 0.01 and not 0.99
    FLearningRateDecay := 1 - FLearningRateDecay;
    if FVerbose then
    MessageProc
    (
      'Learning rate decay set to:'+FloatToStrF(FLearningRateDecay,ffFixed,7,5)
    );
  end;
  if Assigned(FScheduler) then
  begin
    // Scheduler overrides the built-in fixed/decay/cyclical/custom LR logic.
    // It keys on the global step counter (see neuralscheduler.pas); Epoch is
    // passed for interface compatibility. iEpochCount already reflects any
    // cyclical wrap applied above. The epoch loops report the validation
    // metric to the scheduler right after validation computes it.
    fNewLearningRate := FScheduler.NextLR(iEpochCount, FCurrentStep);
  end
  else if Assigned(FCustomLearningRateScheduleFn) then
  begin
    fNewLearningRate := FCustomLearningRateScheduleFn(iEpochCount);
  end
  else if Assigned(FCustomLearningRateScheduleObjFn) then
  begin
    fNewLearningRate := FCustomLearningRateScheduleObjFn(iEpochCount);
  end
  else if FStaircaseEpochs > 1 then
  begin
    iStairCount := iEpochCount div FStaircaseEpochs;
    fNewLearningRate := (fInitialLearningRate * power(1-FLearningRateDecay, iStairCount * FStaircaseEpochs));
  end
  else
  begin
    fNewLearningRate := (fInitialLearningRate * power(1-FLearningRateDecay,iEpochCount));
  end;
  if ( fNewLearningRate <> FCurrentLearningRate ) then
  begin
    FCurrentLearningRate := fNewLearningRate;
    FThreadNN.SetLearningRate(FCurrentLearningRate, FInertia);
    FNN.SetLearningRate(FCurrentLearningRate, FInertia);
    ApplyParamGroupLearningRate();
    if Assigned(FOptimizer) then
    begin
      if (not Assigned(FOptimizer.FNN)) then
      begin
        FOptimizer.SetNN(FNN, Self);
      end;
      FOptimizer.ReSet();
    end;
    if FVerbose then
    MessageProc
    (
      'Learning rate set to: ' + FloatToStrF(FCurrentLearningRate, ffFixed, 7, 5)
    );
  end;
end;

procedure TNeuralFitBase.SetOptimizer(pOptimizer: TNeuralOptimizer);
begin
  if FOptimizerOwned and Assigned(FOptimizer) then FOptimizer.Free;
  FOptimizer := pOptimizer;
  FOptimizerOwned := false;
  FOptimizer.SetNN(FNN, Self);
end;

procedure TNeuralFitBase.SetClipDelta(Value: TNeuralFloat);
begin
  FClipDelta := Value;
  FClipNorm  := 0.0;
end;

procedure TNeuralFitBase.SetClipNorm(Value: TNeuralFloat);
begin
  FClipDelta := 0.0;
  FClipNorm  := Value;
end;

{ TNeuralImageFit }

constructor TNeuralImageFit.Create();
begin
  inherited Create();
  FChannelShiftRate := 0;
  FColorEncoding := 0;
  FHasImgCrop := false;
  FHasResizing := True;
  FHasFlipX := true;
  FHasFlipY := false;
  FHasMakeGray := true;
  FIsSoftmax := true;
  FMaxCropSize := 8;
  FMinBackpropagationError := 0.2;
  FMinBackpropagationErrorProportion := 0.25;
  FMultipleSamplesAtValidation := true;
  FTrainingSampleProcessedCnt := TNNetVolume.Create;
end;

destructor TNeuralImageFit.Destroy();
begin
  FTrainingSampleProcessedCnt.Free;
  inherited Destroy;
end;

procedure TNeuralImageFit.Fit(pNN: TNNet;
  pImgVolumes, pImgValidationVolumes, pImgTestVolumes: TNNetVolumeList;
  pNumClasses, pBatchSize, Epochs: integer);
var
  TestError, TestLoss, TestRate: TNeuralFloat;
  globalStartTime: double;
  procedure RunTest();
  begin
          FWorkingVolumes := FImgTestVolumes;
          FGlobalHit       := 0;
          FGlobalMiss      := 0;
          FGlobalTotalLoss := 0;
          FGlobalErrorSum  := 0;
          FMessageProc('Starting Testing.');
          RunWorkers({$IFDEF FPC}@TestNNThread{$ELSE}TestNNThread{$ENDIF});

          FGlobalTotal := (FGlobalHit + FGlobalMiss);
          if (FGlobalTotal > 0) then
          begin
            TestRate  := FGlobalHit / FGlobalTotal;
            TestLoss  := FGlobalTotalLoss / FGlobalTotal;
            TestError := FGlobalErrorSum / FGlobalTotal;
            FTestAccuracy := TestRate;
          end;

          if (FGlobalTotal > 0) and (FVerbose) then
          begin
            FMessageProc(
              'Epochs: ' + IntToStr(FCurrentEpoch) +
              ' Examples seen:' + IntToStr(FCurrentEpoch * FImgVolumes.Count) +
              ' Test Accuracy: ' + FloatToStrF(TestRate,ffFixed,6,4) +
              ' Test Error: ' + FloatToStrF(TestError,ffFixed,6,4) +
              ' Test Loss: ' + FloatToStrF(TestLoss,ffFixed,6,4) +
              ' Total time: ' + FloatToStrF(((Now() - globalStartTime)) * 24 * 60,ffFixed,6,2) +
              'min'
            );
          end;
  end;
var
  I, MaxIterCnt: integer;
  startTime, totalTimeSeconds: double;
  fileName, FileNameCSV: string;
  CurrentError, CurrentLoss: TNeuralFloat;
  ValidationRate: TNeuralFloat;
  LocalHasValidation: boolean;
  CSVFile: TextFile;
  CurrentAccuracy, AccuracyWithInertia: TNeuralFloat;
  MaxDelta: TNeuralFloat;
  ValidationRecord: TNeuralFloat;
  CSVFileOpen: boolean;

  // zwj: closes the CSV log only when this Fit has it open, so the
  // try/finally below can run safely from any exit path (the guard makes the
  // call a no-op before ReWrite and after the mid-fit reopen/close).
  procedure CloseCSV();
  begin
    if not CSVFileOpen then exit;
    CSVFileOpen := false;
    CloseFile(CSVFile);
  end;
begin
  // zwj: without this try/finally, an exception raised mid-fit (a worker
  // error, a callback, FSaveBest's file I/O) left the CSV handle open until
  // the process ended, locking the .csv file on Windows.
  CSVFileOpen := false;
  try
  FRunning := true;
  FShouldQuit := false;
  FNN := pNN;
  {$IFNDEF HASTHREADS}
  FMaxThreadNum := 1;
  {$ENDIF}
  FCurrentEpoch := FInitialEpoch;
  FCurrentStep := 0;
  FCurrentLearningRate := FInitialLearningRate;
  FImgVolumes := pImgVolumes;
  FTrainingSampleProcessedCnt.Resize(FImgVolumes.Count);
  FImgValidationVolumes := pImgValidationVolumes;
  FImgTestVolumes := pImgTestVolumes;
  LocalHasValidation := False;
  if Assigned(FImgValidationVolumes) then
  begin
    if FImgValidationVolumes.Count>0 then
    begin
      LocalHasValidation := True;
    end;
  end;
  FThreadNum := Min(FMaxThreadNum, FDefaultThreadCount);
  FBatchSize := pBatchSize;
  FMaxEpochs := Epochs;
  if FBatchSize >= FThreadNum then
  begin
    FBatchSize := (FBatchSize div FThreadNum) * FThreadNum;
  end
  else if FBatchSize > 0 then
  begin
    FThreadNum := FBatchSize;
  end
  else
  begin
    FErrorProc('Batch size has to be bigger than zero.');
    FRunning := false;
    exit;
  end;
  FProcs := TNeuralThreadList.Create(FThreadNum);
  FStepSize := FBatchSize;
  if Assigned(FThreadNN) then FThreadNN.Free;
  FThreadNN := TNNetDataParallelism.Create(FNN, FThreadNum);
  {$IFDEF OpenCL}
  if (FPlatformId <> nil) and (FDeviceId <> nil) then
    FThreadNN.EnableOpenCL(FPlatformId, FDeviceId);
  {$ENDIF}
  SetLength(FFinishedThread, FThreadNum);
  FNumClasses := pNumClasses;
  AccuracyWithInertia := 100 / FNumClasses;
  CurrentError := 0;
  CurrentLoss := 0;
  ValidationRate := 0;
  FValidationLoss := 0;
  FValidationError := 0;
  TestRate := 0;
  TestLoss := 0;
  TestError := 0;
  if FSaveBest = SaveBestAccuracy
  then ValidationRecord := 0
  else ValidationRecord := 100;
  totalTimeSeconds := 0;

  FMessageProc('File name is: ' + FFileNameBase);

  FileNameCSV := FFileNameBase + '.csv';
  FileName := FFileNameBase + '.nn';

  AssignFile(CSVFile, FileNameCSV);
  ReWrite(CSVFile);
  CSVFileOpen := true;
  WriteLn(CSVFile, 'epoch,training accuracy,training loss,training error,validation accuracy,validation loss,validation error,learning rate,time,test accuracy,test loss,test error');

  FAvgWeights := nil;
  FAvgWeight := FNN.Clone();

  if FVerbose then
  begin
    MessageProc(
      'Learning rate:' + FloatToStrF(FCurrentLearningRate,ffFixed,8,6) +
      ' Clip norm:' + FloatToStrF(FClipNorm,ffFixed,8,6) +
      ' Clip value:' + FloatToStrF(FClipValue,ffFixed,8,6) +
      ' Clip delta:' + FloatToStrF(FClipDelta,ffFixed,8,6) +
      ' L2 decay:' + FloatToStrF(FL2Decay,ffFixed,8,6) +
      ' Inertia:' + FloatToStrF(FInertia,ffFixed,8,6) +
      ' Batch size:' + IntToStr(FBatchSize) +
      ' Step size:' + IntToStr(FStepSize) +
      ' Staircase ephocs:' + IntToStr(FStaircaseEpochs) +
      ' Min backprop error and proportion:' +
        FloatToStrF(FMinBackpropagationError,ffFixed,4,2)+' '+
        FloatToStrF(FMinBackpropagationErrorProportion,ffFixed,4,2)
    );
    if Assigned(FImgVolumes) then MessageProc('Training images: '+IntToStr(FImgVolumes.Count));
    if Assigned(FImgValidationVolumes) then MessageProc('Validation images: '+IntToStr(FImgValidationVolumes.Count));
    if Assigned(FImgTestVolumes) then MessageProc('Test images: '+IntToStr(FImgTestVolumes.Count));
  end;

  FThreadNN.SetLearningRate(FCurrentLearningRate, FInertia);
  FThreadNN.SetBatchUpdate(true);
  // in batch update mode, threaded NN should not apply L2 (L2 is applied in the main thread).
  FThreadNN.SetL2Decay(0);

  FNN.SetL2Decay(FL2Decay);
  FNN.SetLearningRate(FCurrentLearningRate, FInertia);
  ApplyParamGroupLearningRate();

  if FVerbose then
  begin
    MessageProc('Computing...');
  end;
  if Assigned(FOnStart) then FOnStart(Self);
  globalStartTime := Now();
  while ( (FMaxEpochs > FCurrentEpoch) and Not(FShouldQuit) ) do
  begin
    DispatchEpochBegin(FCurrentEpoch);
    FGlobalErrorSum := 0;
    startTime := Now();
    CheckLearningRate(FCurrentEpoch);
    // the following for command will run 1 epoch
    MaxIterCnt := (FImgVolumes.Count div FStepSize) {$IFDEF MakeQuick}div 10{$ENDIF};
    for I := 1 to MaxIterCnt do
    begin
      if (FShouldQuit) then break;
      RunAccumulatedTrainingBatch({$IFDEF FPC}@RunNNThread{$ELSE}RunNNThread{$ENDIF});
      FGlobalTotal := (FGlobalHit + FGlobalMiss);
      if (FGlobalTotal > 0) then
      begin
        CurrentError := FGlobalErrorSum / FGlobalTotal;
        FCurrentTrainingError := CurrentError;
        CurrentLoss  := FGlobalTotalLoss / FGlobalTotal;
        CurrentAccuracy := (FGlobalHit*100) div FGlobalTotal;
        if (FCurrentEpoch = FInitialEpoch) and (I = 1) then
        begin
          AccuracyWithInertia := CurrentAccuracy;
        end else if (FStepSize < 1280) then
        begin
          AccuracyWithInertia := AccuracyWithInertia*0.99 + CurrentAccuracy*0.01;
        end
        else if (FStepSize < 5120) then
        begin
          AccuracyWithInertia := AccuracyWithInertia*0.9 + CurrentAccuracy*0.1;
        end
        else
        begin
          AccuracyWithInertia := CurrentAccuracy;
        end;
        FTrainingAccuracy := AccuracyWithInertia/100;
      end;

      if ( (FGlobalTotal > 0) and (I mod FLogEveryBatches = 0) ) then
      begin
        totalTimeSeconds := (Now() - startTime) * 24 * 60 * 60;
        if FVerbose then MessageProc
        (
          IntToStr((FGlobalHit + FGlobalMiss) * I + FCurrentEpoch*FImgVolumes.Count) +
          ' Examples seen. Accuracy: ' + FloatToStrF(FTrainingAccuracy,ffFixed,6,4) +
          ' Error: ' + FloatToStrF(CurrentError,ffFixed,10,5) +
          ' Loss: ' + FloatToStrF(CurrentLoss,ffFixed,7,5) +
          ' Threads: ' + IntToStr(FThreadNum) +
          ' Forward time: ' + FloatToStrF(FNN.NNetForwardTime * 24 * 60 * 60,ffFixed,6,2)+'s' +
          ' Backward time: ' + FloatToStrF(FNN.NNetBackwardTime * 24 * 60 * 60,ffFixed,6,2)+'s' +
          ' Step time: ' + FloatToStrF(totalTimeSeconds,ffFixed,6,2) + 's'
        );

        startTime := Now();
      end;
      if Assigned(FOnAfterStep) then FOnAfterStep(Self);
      Inc(FCurrentStep);
      DispatchStepEnd(FCurrentStep);
    end; // of epoch
    {$IFDEF Debug}
    FMessageProc(
      IntToStr(FTrainingSampleProcessedCnt.GetValueCount(0)) +
      ' of samples haven''t been processed.');
    {$ENDIF}

    Inc(FCurrentEpoch);

    if not Assigned(FAvgWeights) then
    begin
      FAvgWeight.CopyWeights(FNN);
      if FAvgWeightEpochCount > 1
      then FAvgWeights := TNNetDataParallelism.Create(FNN, FAvgWeightEpochCount)
      else FAvgWeights := TNNetDataParallelism.Create(FNN, 1)
    end;

    if Not(FShouldQuit) then
    begin
      if FAvgWeightEpochCount > 1 then
      begin
        FAvgWeights.ReplaceAtIdxAndUpdateWeightAvg(FCurrentEpoch mod FAvgWeightEpochCount, FNN, FAvgWeight);
      end
      else
      begin
        FAvgWeight.CopyWeights(FNN);
      end;

      if LocalHasValidation and Not(FShouldQuit) then
      begin
        FWorkingVolumes := FImgValidationVolumes;
        FGlobalHit       := 0;
        FGlobalMiss      := 0;
        FGlobalTotalLoss := 0;
        FGlobalErrorSum  := 0;
        FMessageProc('Starting Validation.');
        RunWorkers({$IFDEF FPC}@TestNNThread{$ELSE}TestNNThread{$ENDIF});

        FGlobalTotal := (FGlobalHit + FGlobalMiss);
        if (FGlobalTotal > 0) then
        begin
          ValidationRate  := FGlobalHit / FGlobalTotal;
          FValidationLoss  := FGlobalTotalLoss / FGlobalTotal;
          FValidationError := FGlobalErrorSum / FGlobalTotal;
          FValidationAccuracy := ValidationRate;
          if Assigned(FScheduler) then FScheduler.ReportMetric(FValidationError);
        end;
        DispatchEvaluate(FCurrentEpoch, FValidationLoss, FValidationAccuracy);

        if (FSaveBest = SaveBestAccuracy) then
        begin
          if (ValidationRate > ValidationRecord) then
          begin
            ValidationRecord := ValidationRate;
            FMessageProc('VALIDATION RECORD! Saving NN at '+fileName);
            FAvgWeight.SaveToFile(fileName);
          end;
        end;

        if (FSaveBest = SaveBestLoss) then
        begin
          if (FValidationLoss < ValidationRecord) then
          begin
            ValidationRecord := FValidationLoss;
            FMessageProc('VALIDATION RECORD! Saving NN at '+fileName);
            FAvgWeight.SaveToFile(fileName);
          end;
        end;

        if (FGlobalTotal > 0) and (FVerbose) then
        begin
          FMessageProc(
            'Epochs: ' + IntToStr(FCurrentEpoch) +
            ' Examples seen:' + IntToStr(FCurrentEpoch * FImgVolumes.Count) +
            ' Validation Accuracy: ' + FloatToStrF(ValidationRate,ffFixed,6,4) +
            ' Validation Error: ' + FloatToStrF(FValidationError,ffFixed,6,4) +
            ' Validation Loss: ' + FloatToStrF(FValidationLoss,ffFixed,6,4) +
            ' Total time: ' + FloatToStrF(((Now() - globalStartTime)) * 24 * 60,ffFixed,6,2) +
            'min'
          );
        end;

        if (ValidationRate >= FTargetAccuracy) then
        begin
          FMessageProc('ValidationRate passed TargetAccuracy.');
          FShouldQuit := true;
          break;
        end;
      end;// Assigned(FImgValidationVolumes)

      if Not(LocalHasValidation) then
      begin
        FMessageProc('Saving NN at '+fileName);
        FAvgWeight.SaveToFile(fileName);
      end;

      if (FCurrentEpoch mod FThreadNN.Count = 0) and (FVerbose) then
      begin
        FThreadNN[0].DebugWeights();
      end;

      if Assigned(FImgTestVolumes) and Not(FShouldQuit) then
      begin
        if ( (FCurrentEpoch mod 10 = 0) and (FCurrentEpoch > 0) ) then
        begin
          RunTest();
        end;
        if (TestRate >= FTargetAccuracy) then
        begin
          FMessageProc('TestRate passed TargetAccuracy.');
          FShouldQuit := true;
          break;
        end;
      end;

      if ( (FCurrentEpoch mod 10 = 0) and (FCurrentEpoch > 0) ) then
      begin
        WriteLn
        (
          CSVFile,
          FCurrentEpoch,',',
          (AccuracyWithInertia/100):6:4,',',
          CurrentLoss:6:4,',',
          CurrentError:6:4,',',
          ValidationRate:6:4,',',
          FValidationLoss:6:4,',',
          FValidationError:6:4,',',
          FCurrentLearningRate:9:7,',',
          Round( (Now() - globalStartTime) * 24 * 60 * 60),',',
          TestRate:6:4,',',
          TestLoss:6:4,',',
          TestError:6:4
        );
      end
      else
      begin
        WriteLn
        (
          CSVFile,
          FCurrentEpoch,',',
          (AccuracyWithInertia/100):6:4,',',
          CurrentLoss:6:4,',',
          CurrentError:6:4,',',
          ValidationRate:6:4,',',
          FValidationLoss:6:4,',',
          FValidationError:6:4,',',
          FCurrentLearningRate:9:7,',',
          Round( (Now() - globalStartTime) * 24 * 60 * 60),',,,'
        );
      end;
      if Assigned(FOnAfterEpoch) then FOnAfterEpoch(Self);

      CloseCSV();
      AssignFile(CSVFile, FileNameCSV);
      Append(CSVFile);
      CSVFileOpen := true;

      MessageProc(
        'Epoch time: ' + FloatToStrF( totalTimeSeconds*(pImgVolumes.Count/(FStepSize*FLogEveryBatches))/60,ffFixed,1,4)+' minutes.' +
        ' '+IntToStr(Epochs)+' epochs: ' + FloatToStrF( Epochs*totalTimeSeconds*(pImgVolumes.Count/(FStepSize*FLogEveryBatches))/3600,ffFixed,1,4)+' hours.');

      MessageProc(
        'Epochs: '+IntToStr(FCurrentEpoch)+
        '. Working time: '+FloatToStrF(Round((Now() - globalStartTime)*2400)/100,ffFixed,4,2)+' hours.');
    end;
    DispatchEpochEnd(FCurrentEpoch);
  end;

  if TestBestAtEnd and Assigned(FImgTestVolumes) and Not(FShouldQuit) then
  begin
    if FileExists(filename) then
    begin
      MessageProc('Loading '+filename+' for final test.');
      FAvgWeight.LoadFromFile(filename);
      RunTest();
      WriteLn
      (
        CSVFile,
        'FINAL TEST',',',
        '',',',
        '',',',
        '',',',
        '',',',
        '',',',
        '',',',
        '',',',
        Round( (Now() - globalStartTime) * 24 * 60 * 60),',',
        TestRate:6:4,',',
        TestLoss:6:4,',',
        TestError:6:4
      );
    end;
  end;

  if FLoadBestAdEnd and FileExists(filename) then
  begin
    MessageProc('Loading best performing results '+filename+'.');
    FNN.LoadFromFile(filename);
  end
  else
  begin
    // Final weights are the averaged weights.
    FNN.CopyWeights(FAvgWeight);
  end;

  FProcs.Free;
  FreeAndNil(FAvgWeight);
  if Assigned(FAvgWeights) then FreeAndNil(FAvgWeights);
  FreeAndNil(FThreadNN);
  CloseCSV();
  FMessageProc('Finished.');
  FRunning := false;
  finally
    CloseCSV();
  end;
end;

procedure TNeuralImageFit.BuildMixedSoftTarget(TargetVolume: TNNetVolume;
  TagA, TagB: integer; Lambda: TNeuralFloat);
begin
  // Soft target := Lambda*onehot(TagA) + (1-Lambda)*onehot(TagB). Adding the
  // two scaled one-hot rows yields a (softmax-convention) row that sums to 1
  // by construction, regardless of whether TagA = TagB. Lambda = 1 reduces to
  // a pure one-hot(TagA), i.e. the unaugmented target.
  TargetVolume.Fill(0);
  TargetVolume.FData[TagA] := TargetVolume.FData[TagA] + Lambda;
  TargetVolume.FData[TagB] := TargetVolume.FData[TagB] + (1.0 - Lambda);
  if not FIsSoftmax then
  begin
    // Match the hard-target convention (positive +0.9 / negative -0.1) used by
    // SetClass(Tag, +0.9, -0.1): remap [0,1] -> [-0.1, 0.9] via value - 0.1.
    TargetVolume.Add(-0.1);
  end;
end;

procedure TNeuralImageFit.RunNNThread(index, threadnum: integer);
var
  BlockSize, BlockSizeRest, CropSizeX, CropSizeY: integer;
  LocalNN: TNNet;
  ImgInput, ImgInputCp: TNNetVolume;
  LocalImg, LocalPartner: TNNetVolume;
  pOutput, vOutput, vOutputError: TNNetVolume;
  I, ImgIdx, PartnerIdx, PartnerTag: integer;
  OutputValue, CurrentLoss: TNeuralFloat;
  LocalHit, LocalMiss: integer;
  LocalTotalLoss, LocalErrorSum, CurrentError: TNeuralFloat;
  DepthCnt, DepthM1: integer;
  LocalChannelShiftRate: TNeuralFloat;
  MixLambda: TNeuralFloat;
  DidBatchMix: boolean;
  CutX0, CutY0, CutBoxW, CutBoxH, CutX, CutY, CutD, CutXMax, CutYMax: integer;
  CutBase, CutRowFloats, CutRowBytes, CutRowStride: integer;
begin
  ImgInput := TNNetVolume.Create();
  ImgInputCp := TNNetVolume.Create();
  pOutput := TNNetVolume.Create(FNumClasses,1,1);
  vOutput := TNNetVolume.Create(FNumClasses,1,1);
  vOutputError := TNNetVolume.Create(FNumClasses,1,1);

  LocalHit := 0;
  LocalMiss := 0;
  LocalTotalLoss := 0;
  LocalErrorSum := 0;

  BlockSize := FBatchSize div FThreadNum;
  BlockSizeRest := FBatchSize mod FThreadNum;

  if (Index < BlockSizeRest) then Inc(BlockSize);

  LocalNN := FThreadNN[Index];
  LocalNN.CopyWeights(FNN);
  LocalNN.ClearTime();
  LocalNN.ClearDeltas();
  LocalNN.EnableDropouts(true);
  for I := 1 to BlockSize do
  begin
    if (FShouldQuit) then Break;
    ImgIdx := Random(FImgVolumes.Count);
    ImgIdx := FTrainingSampleProcessedCnt.GetSmallestIdxInRange(ImgIdx, 100);
    FTrainingSampleProcessedCnt.FData[ImgIdx] := FTrainingSampleProcessedCnt.FData[ImgIdx] + 1;
    LocalImg := FImgVolumes[ImgIdx];

    if FDataAugmentation then
    begin
      if FHasImgCrop then
      begin
        ImgInput.CopyCropping(LocalImg, random(FMaxCropSize), random(FMaxCropSize), LocalImg.SizeX-FMaxCropSize, LocalImg.SizeY-FMaxCropSize);
      end
      else if FHasResizing then
      begin
        CropSizeX := random(FMaxCropSize + 1);
        CropSizeY := random(FMaxCropSize + 1);
        ImgInputCp.CopyCropping(LocalImg, random(CropSizeX), random(CropSizeY),LocalImg.SizeX-CropSizeX, LocalImg.SizeY-CropSizeY);
        ImgInput.CopyResizing(ImgInputCp, LocalImg.SizeX, LocalImg.SizeY);
      end
      else
      begin
        ImgInput.Copy(LocalImg);
      end;

      if FChannelShiftRate > 0 then
      begin
        DepthM1 := ImgInput.Depth - 1;
        for DepthCnt := 0 to DepthM1 do
        begin
          LocalChannelShiftRate := ((random(10000) - 5000) / 5000);
          LocalChannelShiftRate := 1 + (LocalChannelShiftRate * FChannelShiftRate);
          ImgInput.MulAtDepth(DepthCnt, LocalChannelShiftRate);
        end;
      end;

      if (ImgInput.Depth = 3) then
      begin
        if FHasMakeGray and (Random(1000) > 750) then
        begin
          ImgInput.MakeGray(FColorEncoding);
        end;
      end;

      if FHasFlipX and (Random(1000) > 500) then
      begin
        ImgInput.FlipX();
      end;

      if FHasFlipY and (Random(1000) > 500) then
      begin
        ImgInput.FlipY();
      end;

      // Optional opt-in single-image augmentation policy (e.g. RandAugment /
      // TrivialAugment from neuraldatasets), applied in place on top of the
      // built-in flip/crop pipeline. Disabled (nil) by default.
      if Assigned(FImageAugmentationFn) then
        FImageAugmentationFn(ImgInput, index);
    end
    else
    begin
      ImgInput.Copy(LocalImg);
    end;
    ImgInput.Tag := LocalImg.Tag;

    if ImgInput.Tag >= FNumClasses then
    begin
      FErrorProc
      (
        'Invalid image ' + IntToStr(ImgIdx) +
        ' input class: ' + IntToStr(ImgInput.Tag)
      );
      Continue;
    end;

    // Batch-level mixup / CutMix (opt-in). After the per-image policy ran, pair
    // this sample with another randomly drawn training sample and rewrite both
    // the input volume and the (now soft) target as a convex blend. lambda=1
    // (or a no-op CutMix box) reduces EXACTLY to the unaugmented batch.
    DidBatchMix := false;
    MixLambda := 1.0;
    PartnerTag := ImgInput.Tag;
    if FDataAugmentation and (FBatchAugMode <> bamNone) and (FNumClasses > 1)
       and (FImgVolumes.Count > 1)
       and ( (FBatchAugProb >= 1.0) or (Random() < FBatchAugProb) ) then
    begin
      PartnerIdx := Random(FImgVolumes.Count);
      // The partner is only ever READ here (MixVolumes reads B, CutMix Moves
      // rows out of it), so the training volume is blended in place: no
      // per-sample image copy.
      LocalPartner := FImgVolumes[PartnerIdx];
      PartnerTag := LocalPartner.Tag;
      if (PartnerTag < FNumClasses)
         and (LocalPartner.SizeX = ImgInput.SizeX)
         and (LocalPartner.SizeY = ImgInput.SizeY)
         and (LocalPartner.Depth = ImgInput.Depth) then
      begin
        MixLambda := RandomBetaValue(FBatchAugAlpha);
        if FBatchAugMode = bamMixup then
        begin
          // ImgInput := lambda*ImgInput + (1-lambda)*Partner
          MixVolumes(ImgInput, ImgInput, LocalPartner, MixLambda);
          DidBatchMix := true;
        end
        else // bamCutMix
        begin
          ComputeCutMixBox(ImgInput.SizeX, ImgInput.SizeY, MixLambda,
            Random(), Random(), CutX0, CutY0, CutBoxW, CutBoxH);
          if (CutBoxW > 0) and (CutBoxH > 0) then
          begin
            CutXMax := CutX0 + CutBoxW - 1;
            CutYMax := CutY0 + CutBoxH - 1;
            DepthM1 := ImgInput.Depth - 1;
            // App E: for a fixed row the whole X-run is contiguous (consecutive
            // X positions are Depth apart), so paste each row with one Move of
            // CutBoxW*Depth floats. Bit-exact (no float op).
            CutRowFloats := CutBoxW * (DepthM1 + 1);
            CutRowBytes := CutRowFloats * csNeuralFloatSize;
            CutRowStride := ImgInput.GetRawPos(0, 1);   // SizeX*Depth: one row apart
            CutBase := ImgInput.GetRawPos(CutX0, CutY0, 0);
            for CutY := CutY0 to CutYMax do
            begin
              Move(LocalPartner.FData[CutBase], ImgInput.FData[CutBase], CutRowBytes);
              Inc(CutBase, CutRowStride);
            end;
          end;
          // True pasted-area fraction (clamped box may shrink at borders).
          MixLambda := 1.0 -
            (CutBoxW * CutBoxH) / (ImgInput.SizeX * ImgInput.SizeY);
          DidBatchMix := true;
        end;
      end;
    end;

    LocalNN.Compute( ImgInput );
    LocalNN.GetOutput( pOutput );

    if DidBatchMix and (MixLambda < 1.0) then
    begin
      BuildMixedSoftTarget(vOutput, ImgInput.Tag, PartnerTag, MixLambda);
    end
    else if FIsSoftmax
      then vOutput.SetClassForSoftMax( ImgInput.Tag )
      else vOutput.SetClass( ImgInput.Tag, +0.9, -0.1);
    // Optional label smoothing on the TRAINING target only (no-op when
    // LabelSmoothing = 0). Validation/test targets stay hard one-hot.
    ApplyLabelSmoothing( vOutput );

    CurrentError := vOutput.SumDiff( pOutput );
    LocalErrorSum := LocalErrorSum + CurrentError;
    OutputValue := pOutput.FData[ ImgInput.Tag ];
    if Not(FIsSoftmax) then
    begin
      OutputValue := Max(OutputValue, 0.001);
    end;

    if
      (CurrentError > FMinBackpropagationError) or
      (
        (FCurrentTrainingError>0) and
        (CurrentError > FCurrentTrainingError*FMinBackpropagationErrorProportion)
      ) then
    begin
      BackpropagateSample(LocalNN, ImgInput, vOutput, pOutput, vOutputError, Index);
    end
    else
    begin
      // TODO: this is an experiment to be tested:
      // decreases probability to train with good sample.
      // FTrainingSampleProcessedCnt.FData[ImgIdx] := FTrainingSampleProcessedCnt.FData[ImgIdx] + 1;
    end;

    // Per-sample tripwire. A non-finite activation or gradient reaches the
    // output layer in all but pathological cases, and SumDiff then returns
    // NaN or an infinity, so this scalar test stands in for the full scan. The
    // batch-level scan after the loop catches the residue - a value a pooling
    // comparison dropped, or one confined to OutputError - and still runs
    // before any delta leaves this thread.
    if FNaNGuard and (IsNan(CurrentError) or IsInfinite(CurrentError)) then
    begin
      if NaNGuardTripped(LocalNN) then Break;
    end;

    if (OutputValue > 0) then
    begin
      CurrentLoss := -pcr_logf(OutputValue);
    end
    else
    begin
      {$IFDEF Debug}
      //FErrorProc('Error - invalid output value at loss function:' + FloatToStrF(OutputValue,ffFixed,6,4));
      {$ENDIF}
      CurrentLoss := 100;
    end;
    LocalTotalLoss := LocalTotalLoss + CurrentLoss;

    if pOutput.GetClass() = LocalImg.Tag then
    begin
      Inc(LocalHit);
    end
    else
    begin
      Inc(LocalMiss);
    end;
  end; // of for

  // Batch-level NaN guard: the expensive locating scan runs once per micro-batch
  // instead of once per sample, still ahead of every delta merge below.
  if FNaNGuard and Not(FShouldQuit) then NaNGuardTripped(LocalNN);

  // Full binary-tree delta reduction: the atomic increment publishes a
  // subtree's deltas and the atomic read acquires them.
  ReduceThreadDeltas(Index, LocalNN);

  {$IFDEF HASTHREADS}EnterCriticalSection(FCritSec);{$ENDIF}
  FGlobalHit       := FGlobalHit + LocalHit;
  FGlobalMiss      := FGlobalMiss + LocalMiss;
  FGlobalTotalLoss := FGlobalTotalLoss + LocalTotalLoss;
  FGlobalErrorSum  := FGlobalErrorSum + LocalErrorSum;

  FNN.NNetForwardTime := FNN.NNetForwardTime + LocalNN.NNetForwardTime;
  FNN.NNetBackwardTime := FNN.NNetBackwardTime + LocalNN.NNetBackwardTime;
  // The tree above left the whole batch's deltas in thread 0, so only thread 0
  // still has anything to add to FNN - one full-parameter pass under the lock
  // instead of one per stride-4 thread.
  {$IFDEF Debug}
  if Index = 0 then FNN.SumDeltas(LocalNN);
  {$ELSE}
  if Index = 0 then FNN.SumDeltasNoChecks(LocalNN);
  {$ENDIF}
  {$IFDEF HASTHREADS}LeaveCriticalSection(FCritSec);{$ENDIF}
  ImgInputCp.Free;
  ImgInput.Free;
  vOutput.Free;
  vOutputError.Free;
  pOutput.Free;
end;

procedure TNeuralImageFit.TestNNThread(index, threadnum: integer);
var
  BlockSize: integer;
  LocalNN: TNNet;
  ImgInput, ImgInputCp: TNNetVolume;
  LocalImg, CropSrc: TNNetVolume;
  pOutput, vOutput, sumOutput: TNNetVolume;
  I, ImgIdx: integer;
  StartPos, FinishPos: integer;
  OutputValue, CurrentLoss: TNeuralFloat;
  LocalHit, LocalMiss: integer;
  LocalTotalLoss, LocalErrorSum: TNeuralFloat;
  PredictedClass: integer;
  TotalDiv: TNeuralFloat;
  HalfCrop: integer;
begin
  HalfCrop := FMaxCropSize shr 1;
  ImgInput := TNNetVolume.Create();
  ImgInputCp := TNNetVolume.Create();
  pOutput := TNNetVolume.Create(FNumClasses,1,1);
  vOutput := TNNetVolume.Create(FNumClasses,1,1);
  sumOutput := TNNetVolume.Create(FNumClasses,1,1);

  LocalHit := 0;
  LocalMiss := 0;
  LocalTotalLoss := 0;
  LocalErrorSum := 0;

  BlockSize := (FWorkingVolumes.Count div FThreadNum) {$IFDEF MakeQuick}div 10{$ENDIF};
  StartPos  := BlockSize * index;
  FinishPos := BlockSize * (index + 1) - 1;

  if index = (FThreadNum-1) then
  begin
    FinishPos := FWorkingVolumes.Count - 1;
  end;

  LocalNN := FThreadNN[Index];
  LocalNN.CopyWeights(FAvgWeight);
  LocalNN.EnableDropouts(false);
  for I := StartPos to FinishPos do
  begin
    if FShouldQuit then Break;
    sumOutput.Fill(0);
    ImgIdx := I;
    LocalImg := FWorkingVolumes[ImgIdx];

    if FHasImgCrop then
    begin
      // Note: crop bounds intentionally read sizes from FImgVolumes[ImgIdx]
      // (preserved as-is), while the crop source is FWorkingVolumes[ImgIdx].
      CropSrc := FImgVolumes[ImgIdx];  // #7: bind list element once
      ImgInput.CopyCropping(LocalImg, HalfCrop, HalfCrop, CropSrc.SizeX-FMaxCropSize, CropSrc.SizeY-FMaxCropSize);
    end
    else
    begin
      ImgInput.Copy(LocalImg);
    end;

    ImgInput.Tag := LocalImg.Tag;

    LocalNN.Compute( ImgInput );
    LocalNN.GetOutput( pOutput );
    if FMultipleSamplesAtValidation then
    begin
      TotalDiv := 1;
      sumOutput.Add( pOutput );

      if FHasFlipX then
      begin
        ImgInput.FlipX();
        TotalDiv := TotalDiv + 1;
        LocalNN.Compute( ImgInput );
        LocalNN.GetOutput( pOutput );
        sumOutput.Add( pOutput );
      end;

      if FHasFlipY then
      begin
        ImgInput.FlipY();
        TotalDiv := TotalDiv + 1;
        LocalNN.Compute( ImgInput );
        LocalNN.GetOutput( pOutput );
        sumOutput.Add( pOutput );
      end;

      if ((FMaxCropSize >= 2) and Not(FHasImgCrop)) then
      begin
        ImgInputCp.CopyCropping(ImgInput, HalfCrop, HalfCrop, ImgInput.SizeX - FMaxCropSize, ImgInput.SizeY - FMaxCropSize);
        ImgInput.CopyResizing(ImgInputCp, ImgInput.SizeX, ImgInput.SizeY);
        LocalNN.Compute( ImgInput );
        LocalNN.GetOutput( pOutput );
        sumOutput.Add( pOutput );
        TotalDiv := TotalDiv + 1;
      end;
      sumOutput.Divi(TotalDiv);

      pOutput.Copy(sumOutput);
    end;

    vOutput.SetClassForSoftMax( ImgInput.Tag );
    LocalErrorSum := LocalErrorSum + vOutput.SumDiff( pOutput );

    OutputValue := pOutput.FData[ ImgInput.Tag ];
    if Not(FIsSoftmax) then OutputValue := OutputValue + 0.5001;

    if (OutputValue > 0) then
    begin
      CurrentLoss := -pcr_logf(OutputValue);
    end
    else
    begin
      {$IFDEF Debug}
      //FErrorProc('Error - invalid output value at loss function:' + FloatToStrF(OutputValue,ffFixed,6,4));
      {$ENDIF}
      CurrentLoss := 100;
    end;
    LocalTotalLoss := LocalTotalLoss + CurrentLoss;

    PredictedClass := pOutput.GetClass();
    if PredictedClass = ImgInput.Tag then
    begin
      Inc(LocalHit);
    end
    else
    begin
      Inc(LocalMiss);
    end;
  end; // of for

  {$IFDEF HASTHREADS}EnterCriticalSection(FCritSec);{$ENDIF}
  FGlobalHit       := FGlobalHit + LocalHit;
  FGlobalMiss      := FGlobalMiss + LocalMiss;
  FGlobalTotalLoss := FGlobalTotalLoss + LocalTotalLoss;
  FGlobalErrorSum  := FGlobalErrorSum + LocalErrorSum;
  {$IFDEF HASTHREADS}LeaveCriticalSection(FCritSec);{$ENDIF}

  sumOutput.Free;
  ImgInputCp.Free;
  ImgInput.Free;
  vOutput.Free;
  pOutput.Free;
end;

procedure TNeuralFitWithImageBase.ClassifyImage(pNN: TNNet; pImgInput, pOutput: TNNetVolume);
var
  ImgInput, ImgInputCp: TNNetVolume;
  sumOutput: TNNetVolume;
  TotalDiv: TNeuralFloat;
  HalfCrop: integer;
begin
  HalfCrop := FMaxCropSize shr 1;
  ImgInput := TNNetVolume.Create();
  ImgInputCp := TNNetVolume.Create();
  sumOutput := TNNetVolume.Create(pNN.GetLastLayer().Output);
  sumOutput.Fill(0);

  ImgInput.Copy( pImgInput );
  pNN.Compute( ImgInput );
  pNN.GetOutput( pOutput );

  if FMultipleSamplesAtValidation then
  begin
    TotalDiv := 1;
    sumOutput.Add( pOutput );

    if FHasFlipX then
    begin
      ImgInput.FlipX();
      TotalDiv := TotalDiv + 1;
      pNN.Compute( ImgInput );
      pNN.GetOutput( pOutput );
      sumOutput.Add( pOutput );
    end;

    if FHasFlipY then
    begin
      ImgInput.FlipY();
      TotalDiv := TotalDiv + 1;
      pNN.Compute( ImgInput );
      pNN.GetOutput( pOutput );
      sumOutput.Add( pOutput );
      ImgInput.FlipY();
    end;

    if FMaxCropSize >= 2 then
    begin
      ImgInputCp.CopyCropping(ImgInput, HalfCrop, HalfCrop, ImgInput.SizeX - FMaxCropSize, ImgInput.SizeY - FMaxCropSize);
      ImgInput.CopyResizing(ImgInputCp, ImgInput.SizeX, ImgInput.SizeY);
      pNN.Compute( ImgInput );
      pNN.GetOutput( pOutput );
      sumOutput.Add( pOutput );
      TotalDiv := TotalDiv + 1;
    end;
    sumOutput.Divi(TotalDiv);

    pOutput.Copy(sumOutput);
  end;

  sumOutput.Free;
  ImgInputCp.Free;
  ImgInput.Free;
end;

procedure TNeuralFitWithImageBase.ClassifyImageFromFile(pNN: TNNet;
  pFilename: string; pOutput: TNNetVolume);
var
  vInputImage: TNNetVolume;
  InputSizeX, InputSizeY, NumberOfClasses: integer;
begin
  vInputImage := TNNetVolume.Create();
  InputSizeX := pNN.Layers[0].Output.SizeX;
  InputSizeY := pNN.Layers[0].Output.SizeY;
  NumberOfClasses := pNN.GetLastLayer().Output.Size;
  if pOutput.Size <> NumberOfClasses then pOutput.ReSize(pNN.GetLastLayer().Output);
  pOutput.Fill(0);
  if LoadImageFromFileIntoVolume(
      pFilename, vInputImage, InputSizeX, InputSizeY,
      {EncodeNeuronalInput=}csEncodeRGB) then
  begin
    ClassifyImage(pNN, vInputImage, pOutput);
  end;
  vInputImage.Free;
end;

function TNeuralFitWithImageBase.ClassifyImageFromFile(pNN: TNNet;
  pFilename: string): integer;
var
  vOutput: TNNetVolume;
begin
  vOutput := TNNetVolume.Create();
  ClassifyImageFromFile(pNN, pFilename, vOutput);
  Result := vOutput.GetClass();
  vOutput.Free;
end;

procedure TNeuralFitWithImageBase.EnableDefaultImageTreatment();
begin
  FColorEncoding := 0;
  FHasImgCrop := false;
  FHasResizing := True;
  FHasFlipX := True;
  FHasFlipY := false;
  FHasMakeGray := True;
  FMaxCropSize := 8;
  FMinBackpropagationError := 0.2;
  FMinBackpropagationErrorProportion := 0.25;
  FMultipleSamplesAtValidation := True;
end;

end.
