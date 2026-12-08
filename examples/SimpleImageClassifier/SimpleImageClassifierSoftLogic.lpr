program SimpleImageClassifierSoftLogic;
(*
 Coded by Joao Paulo Schwarz Schuler.
 https://github.com/joaopauloschuler/neural-api

 Experimental comparison of SimpleImageClassifier against a variant where the
 third TNNetConvolutionReLU(64) is replaced by a soft logic block:
   A = sigmoid(conv3x3(32)), B = sigmoid(conv3x3(32)) from the same input,
   AND = A*B (TNNetCellMulByCell), OR = A+B-A*B (TNNetCellOrByCell),
   DeepConcat(AND, OR) -> 64 channels.

 Usage: SimpleImageClassifierSoftLogic [baseline|logic] [epochs=1]
*)
{$mode objfpc}{$H+}

uses {$IFDEF UNIX} cthreads, {$ENDIF}
  Classes, SysUtils, CustApp, neuralnetwork, neuralvolume,
  Math, neuraldatasets, neuralfit, neuralthread;

type
  TTestCNNAlgo = class(TCustomApplication)
  protected
    procedure DoRun; override;
  end;

  procedure TTestCNNAlgo.DoRun;
  var
    NN: TNNet;
    NeuralFit: TNeuralImageFit;
    ImgTrainingVolumes, ImgValidationVolumes, ImgTestVolumes: TNNetVolumeList;
    Variant: string;
    Epochs: integer;
    LogicInput, BranchA, BranchB, GateAnd, GateOr: TNNetLayer;
  begin
    Variant := 'baseline';
    Epochs := 1;
    if ParamCount >= 1 then Variant := LowerCase(ParamStr(1));
    if ParamCount >= 2 then Epochs := StrToIntDef(ParamStr(2), 1);
    if (Variant <> 'baseline') and (Variant <> 'logic') then
    begin
      WriteLn('Usage: SimpleImageClassifierSoftLogic [baseline|logic] [epochs=1]');
      Terminate;
      exit;
    end;
    WriteLn('Variant: ', Variant, '  Epochs: ', Epochs);

    RandSeed := 20261208;
    WriteLn('Creating Neural Network...');
    NN := TNNet.Create();
    if Variant = 'baseline' then
    begin
      NN.AddLayer([
        TNNetInput.Create(32, 32, 3),
        TNNetConvolutionLinear.Create({Features=}64, {FeatureSize=}5, {Padding=}2, {Stride=}1, {SuppressBias=}1),
        TNNetMaxPool.Create(4),
        TNNetMovingStdNormalization.Create(),
        TNNetConvolutionReLU.Create({Features=}64, {FeatureSize=}3, {Padding=}1, {Stride=}1, {SuppressBias=}1),
        TNNetConvolutionReLU.Create({Features=}64, {FeatureSize=}3, {Padding=}1, {Stride=}1, {SuppressBias=}1),
        TNNetConvolutionReLU.Create({Features=}64, {FeatureSize=}3, {Padding=}1, {Stride=}1, {SuppressBias=}1),
        TNNetConvolutionReLU.Create({Features=}64, {FeatureSize=}3, {Padding=}1, {Stride=}1, {SuppressBias=}1),
        TNNetDropout.Create(0.5),
        TNNetMaxPool.Create(2),
        TNNetFullConnectLinear.Create(10),
        TNNetSoftMax.Create({SkipBackpropDerivative=}1)
      ]);
    end
    else
    begin
      NN.AddLayer([
        TNNetInput.Create(32, 32, 3),
        TNNetConvolutionLinear.Create({Features=}64, {FeatureSize=}5, {Padding=}2, {Stride=}1, {SuppressBias=}1),
        TNNetMaxPool.Create(4),
        TNNetMovingStdNormalization.Create(),
        TNNetConvolutionReLU.Create({Features=}64, {FeatureSize=}3, {Padding=}1, {Stride=}1, {SuppressBias=}1)
      ]);
      // Output of the second ConvolutionReLU feeds both logic branches.
      LogicInput := NN.AddLayer(
        TNNetConvolutionReLU.Create({Features=}64, {FeatureSize=}3, {Padding=}1, {Stride=}1, {SuppressBias=}1));
      // Branch A.
      NN.AddLayer(TNNetConvolutionLinear.Create({Features=}32, {FeatureSize=}3, {Padding=}1, {Stride=}1, {SuppressBias=}0));
      BranchA := NN.AddLayer(TNNetSigmoid.Create());
      // Branch B, from the same input.
      NN.AddLayerAfter(TNNetConvolutionLinear.Create({Features=}32, {FeatureSize=}3, {Padding=}1, {Stride=}1, {SuppressBias=}0), LogicInput);
      BranchB := NN.AddLayer(TNNetSigmoid.Create());
      GateAnd := NN.AddLayer(TNNetCellMulByCell.Create(BranchA, BranchB));
      GateOr := NN.AddLayer(TNNetCellOrByCell.Create(BranchA, BranchB));
      NN.AddLayer(TNNetDeepConcat.Create([GateAnd, GateOr]));
      NN.AddLayer([
        TNNetConvolutionReLU.Create({Features=}64, {FeatureSize=}3, {Padding=}1, {Stride=}1, {SuppressBias=}1),
        TNNetDropout.Create(0.5),
        TNNetMaxPool.Create(2),
        TNNetFullConnectLinear.Create(10),
        TNNetSoftMax.Create({SkipBackpropDerivative=}1)
      ]);
    end;
    NN.DebugStructure();
    WriteLn('Weight count: ', NN.CountWeights());
    if not CheckCIFARFile() then
    begin
      NN.Free;
      Terminate;
      exit;
    end;
    CreateCifar10Volumes(ImgTrainingVolumes, ImgValidationVolumes, ImgTestVolumes);

    NeuralFit := TNeuralImageFit.Create;
    NeuralFit.FileNameBase := 'SimpleImageClassifierSoftLogic-'+Variant+'-'+IntToStr(GetProcessId());
    NeuralFit.InitialLearningRate := 0.001;
    NeuralFit.LearningRateDecay := 0.01;
    NeuralFit.StaircaseEpochs := 10;
    NeuralFit.Inertia := 0.9;
    NeuralFit.L2Decay := 0;
    NeuralFit.Fit(NN, ImgTrainingVolumes, ImgValidationVolumes, ImgTestVolumes, {NumClasses=}10, {batchsize=}64, {epochs=}Epochs);
    NeuralFit.Free;

    NN.Free;
    ImgTestVolumes.Free;
    ImgValidationVolumes.Free;
    ImgTrainingVolumes.Free;
    Terminate;
  end;

var
  Application: TTestCNNAlgo;
begin
  Application := TTestCNNAlgo.Create(nil);
  Application.Title:='CIFAR-10 Soft Logic Classification Example';
  Application.Run;
  Application.Free;
end.
