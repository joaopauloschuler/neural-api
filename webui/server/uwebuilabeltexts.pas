unit uwebuilabeltexts;

(*
uwebuilabeltexts
Copyright (C) 2026 Joao Paulo Schwarz Schuler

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

Coded by Claude (AI).
*)

// uwebuilabeltexts -- the routes of Label Texts from Examples: a compute job
// trains a small network on the rows of a table that have a label, compares it
// with always the commonest label on rows it never saw, and labels the other
// rows. The network reads the words, the pairs of neighbouring words and the
// trigrams of a text, so it needs no model and takes any language. The table,
// the network and its encoder become an output.
//   POST /api/label-texts  {"name", "columns", "column", "label_column", "rows"}
//   GET  /api/label-texts  the limits of a request
//   POST /api/label-texts/<id>/fill  the same; labels another table
//   POST /api/label-texts/<id>/try   {"text"}: labels one text at once

{$mode objfpc}{$H+}

interface

uses
  SysUtils, Types, fpjson, fphttpserver, neuralvolume, neuralnetwork,
  uwebuihttp, uwebuijobs, uwebuioutputs, uwebuismallnetworks,
  uwebuipredictcolumn, uwebuifindduplicates;

const
  csWebUILabelTextsPath = '/api/label-texts';
  csWebUITextLabelsKind = 'text_labels';
  csWebUILabelMaxTextChars = 10000;
  csWebUILabelMaxLabels = 50;
  csWebUILabelMaxLabelChars = 200;
  csWebUILabelMinLabelledRows = 50;    // of labels that are learned
  csWebUILabelMinLabelRows = 5;        // a rarer label is not learned
  csWebUILabelInputCount = 4096;
  csWebUILabelMaxScores = 3;

type
  // What a text sets of the network's inputs, by position; the others are 0.
  TWebUITextInput = record
    Position: integer;
    Value: TNeuralFloat;
  end;
  TWebUITextInputs = array of TWebUITextInput;

  TWebUILabelledText = record
    Inputs: TWebUITextInputs;
    LabelPos: integer;
  end;
  TWebUILabelledTexts = array of TWebUILabelledText;

  TWebUILabelScore = record
    Name: string;
    Confidence: double;                // 0 to 1
  end;
  TWebUILabelScores = array of TWebUILabelScore;

  // A network with its labels and the inputs its training texts used.
  // Coded by Claude (AI).
  TWebUITextLabeller = class(TWebUIStoredPredictor)
  private
    FLabels: TWebUIValueCounts;
    FColumnName: string;               // of the labels
    FIsUsed: array[0..csWebUILabelInputCount - 1] of boolean;
    // False when no input of the text was used in the training.
    function FillInput(const Inputs: TWebUITextInputs;
      Volume: TNNetVolume): boolean;
  protected
    procedure AddLayers(IsTrainable: boolean); override;
    procedure ReadEncoder(const Text: string); override;
  public
    // ALabels: the labels to learn with their rows.
    procedure LearnEncoder(const ALabels: TWebUIValueCounts;
      const AColumnName: string; const TrainingTexts: TWebUILabelledTexts);
    function EncoderText(): string; override;
    // The best labels, the best one first, at most csWebUILabelMaxScores. Each
    // Confidence is 0 when no input of the text was used in the training.
    function ScoresOf(const Inputs: TWebUITextInputs): TWebUILabelScores;
    property Labels: TWebUIValueCounts read FLabels;
    property ColumnName: string read FColumnName;
  end;

  TWebUILabelTable = record
    Source: TWebUIDuplicatesTable;     // Column is the one with the texts
    LabelColumn: integer;
    IsColumnAdded: boolean;            // the rows have no cell for LabelColumn
    Labels: TStringArray;              // trimmed, per row; '' for none
  end;

  // The jobs of this unit: each labels the rows of its table that have a text
  // and no label, and saves the table.
  // Coded by Claude (AI).
  TWebUITextLabelsJob = class(TWebUISmallNetworkJob)
  protected
    FTable: TWebUILabelTable;
    FLabeller: TWebUITextLabeller;     // owned
    // Reports every 256th row and ends the work on a Stop.
    procedure ReportRow(RowPos, RowCount: integer; const Doing: string);
    procedure FillAndSave(const FileName: string; Info: TJSONObject);
    procedure Finished(); override;
    function GenerateFailureText(const Reason: string): string; override;
  public
    // Takes ownership of ASettings; its columns and source are added.
    constructor Create(AStore: TWebUIOutputStore; const ATable: TWebUILabelTable;
      ASettings: TJSONObject; AStepDelayMs: integer);
    destructor Destroy; override;
  end;

  // Trains and measures the network, and stores it beside the table.
  TWebUITextLabelsTrainingJob = class(TWebUITextLabelsJob)
  private
    FLabels: TWebUIValueCounts;
    FLeftOutLabels: TStringArray;
    // Of each label 15% are held out and 15% end the training, at least one row
    // each; the others train.
    procedure SplitRows(out TrainingRows, StoppingRows,
      HeldOutRows: TIntegerDynArray);
    function LabelPosition(RowPos: integer): integer;
    function EncodeRows(const RowPositions: TIntegerDynArray): TWebUILabelledTexts;
    procedure Measure(const HeldOutRows: TIntegerDynArray; TrainingCount: integer;
      Info: TJSONObject);
    // The rows of HeldOutRows whose text one of LearnedRows has too.
    function RepeatedCount(const HeldOutRows, LearnedRows: TIntegerDynArray):
      integer;
  protected
    procedure WriteOutput(const FileName: string; Info: TJSONObject); override;
  public
    constructor Create(AStore: TWebUIOutputStore; const ATable: TWebUILabelTable;
      const ALabels: TWebUIValueCounts; const ALeftOutLabels: TStringArray;
      AStepDelayMs: integer);
  end;

  // Labels another table with a stored network.
  TWebUITextLabelsFillJob = class(TWebUITextLabelsJob)
  private
    FPredictorInfo: TJSONObject;       // owned
  protected
    procedure WriteOutput(const FileName: string; Info: TJSONObject); override;
  public
    // Takes ownership of ALabeller, which has its network; PredictorItem is its
    // output.
    constructor Create(AStore: TWebUIOutputStore; const ATable: TWebUILabelTable;
      ALabeller: TWebUITextLabeller; PredictorItem: TJSONObject;
      AStepDelayMs: integer);
    destructor Destroy; override;
  end;

  // The routes of Label Texts from Examples.
  TWebUILabelTextsFeature = class(TWebUISmallNetworkFeature)
  private
    procedure HandleLimits(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleLabel(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    // <id>/fill and <id>/try, which are one route.
    procedure HandleWithPredictor(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    // Each gives nil with the refusal.
    function CreateTrainingJob(RequestObject: TJSONObject; out Status: integer;
      out ErrorCode, ErrorText: string): TWebUIJob;
    function CreateFillJob(const Id: string; RequestObject: TJSONObject;
      out Status: integer; out ErrorCode, ErrorText: string): TWebUIJob;
    function CreateTryAnswer(const Id: string; RequestObject: TJSONObject;
      out Status: integer; out ErrorCode, ErrorText: string): TJSONObject;
  public
    constructor Create(AStore: TWebUIOutputStore);
    procedure RegisterRoutes(); override;
  end;

// The inputs a text sets. Each word, pair of neighbouring words and trigram has
// a hashed position; each of these three groups has length 1.
function TextInputsOf(const Text: string): TWebUITextInputs;

implementation

uses
  Classes, Math, StrUtils, neuralminhash, neuralhftokenizer, uwebuicheckpoints,
  uwebuidatasets, uwebuisavedtables, uwebuitextlists;

const
  csTableFields: array[0..4] of string = ('name', 'columns', 'column',
    'label_column', 'rows');
  csTryFields: array[0..0] of string = ('text');
  csLabelsInvalid = 'labels_invalid';
  csEncoderVersion = 1;
  csNeuronCount = 32;
  // Of the rows of each label: the share that ends the training early, and the
  // share the network is measured on.
  csHeldOutShare = 0.15;
  // As many samples in all epochs together, within the least and most epochs.
  csTrainingSamples = 300000;
  csMinEpochs = 20;
  csMaxEpochs = 200;
  // Texts that are easy to tell apart lower the loss a little in every epoch,
  // and each time the fit writes the network.
  csLeastLossGain = 0.01;
  // The values of a text are small; larger ones need fewer epochs.
  csInputScale = 4;
  csReportRows = 256;

type
  // The fit on encoded texts.
  // Coded by Claude (AI).
  TWebUITextLabelsFit = class(TWebUISmallNetworkFit)
  private
    FLabeller: TWebUITextLabeller;     // not owned
    FTraining, FStopping: TWebUILabelledTexts;
    procedure LoadSample(const Sample: TWebUILabelledText;
      pInput, pOutput: TNNetVolume);
  protected
    procedure LoadTrainingSample(SamplePos: integer;
      pInput, pOutput: TNNetVolume); override;
    procedure LoadStoppingSample(SamplePos: integer;
      pInput, pOutput: TNNetVolume); override;
  public
    constructor Create(ALabeller: TWebUITextLabeller;
      const ATraining, AStopping: TWebUILabelledTexts); reintroduce;
  end;

function LabelTableRule(): TWebUITableRule;
begin
  Result.ToolName := 'Label Texts from Examples';
  Result.Purpose := 'to read';
  Result.MinRows := 1;
  Result.MaxTextChars := csWebUILabelMaxTextChars;
  Result.MaxTotalChars := csWebUIDuplicatesMaxSourceChars;
end;

// Text without the spaces around it. UTF8Trim also cuts off "…".
function WithoutOuterSpaces(const Text: string): string;
var
  Position, CharStart, FirstPos, EndPos: integer;
begin
  Position := 1;
  FirstPos := 1;
  EndPos := 1;
  while Position <= Length(Text) do
  begin
    CharStart := Position;
    if IsSpaceCodePoint(NextCodePoint(Text, Position)) then continue;
    if EndPos = 1 then FirstPos := CharStart;
    EndPos := Position;
  end;
  Result := Copy(Text, FirstPos, EndPos - FirstPos);
end;

function IsBlankText(const Text: string): boolean;
begin
  Result := WithoutOuterSpaces(Text) = '';
end;

function TextInputsOf(const Text: string): TWebUITextInputs;
var
  Counts: array[0..csWebUILabelInputCount - 1] of integer;
  Values: array[0..csWebUILabelInputCount - 1] of double;
  Comparable: string;
  Position, InputCount, WordStart, LastWordStart, CharPos: integer;
  Trigram: UInt64;

  // Group: a letter that gives equal features of two groups two positions.
  procedure AddFeature(Group: char; P: PAnsiChar; Len: integer);
  begin
    Inc(Counts[FNV1a32Continue(FNV1a32(@Group, 1), P, Len) mod
      csWebUILabelInputCount]);
  end;

  procedure CloseGroup();
  var
    CountPos: integer;
    SquareSum: double;
  begin
    SquareSum := 0;
    for CountPos := 0 to High(Counts) do
      if Counts[CountPos] > 0 then
        SquareSum := SquareSum + Sqr(1 + Ln(Counts[CountPos]));
    if SquareSum = 0 then exit;
    for CountPos := 0 to High(Counts) do
      if Counts[CountPos] > 0 then
        Values[CountPos] := Values[CountPos] + (1 + Ln(Counts[CountPos])) /
          Sqrt(SquareSum);
    FillChar(Counts, SizeOf(Counts), 0);
  end;

begin
  Result := nil;
  FillChar(Counts, SizeOf(Counts), 0);
  FillChar(Values, SizeOf(Values), 0);
  Comparable := ComparableText(Text, false);
  if Comparable = '' then exit;
  // One space is between two words, so a pair is a part of the text too.
  WordStart := 1;
  for CharPos := 1 to Length(Comparable) + 1 do
    if (CharPos > Length(Comparable)) or (Comparable[CharPos] = ' ') then
    begin
      AddFeature('w', @Comparable[WordStart], CharPos - WordStart);
      WordStart := CharPos + 1;
    end;
  CloseGroup();
  WordStart := 1;
  LastWordStart := 0;
  for CharPos := 1 to Length(Comparable) + 1 do
    if (CharPos > Length(Comparable)) or (Comparable[CharPos] = ' ') then
    begin
      if LastWordStart > 0 then
        AddFeature('p', @Comparable[LastWordStart], CharPos - LastWordStart);
      LastWordStart := WordStart;
      WordStart := CharPos + 1;
    end;
  CloseGroup();
  for Trigram in TrigramsOf(' ' + Comparable + ' ') do
    AddFeature('t', @Trigram, SizeOf(Trigram));
  CloseGroup();
  InputCount := 0;
  for Position := 0 to High(Values) do
    if Values[Position] > 0 then Inc(InputCount);
  SetLength(Result, InputCount);
  InputCount := 0;
  for Position := 0 to High(Values) do
    if Values[Position] > 0 then
    begin
      Result[InputCount].Position := Position;
      Result[InputCount].Value := Values[Position];
      Inc(InputCount);
    end;
end;

{ TWebUITextLabeller }

procedure TWebUITextLabeller.LearnEncoder(const ALabels: TWebUIValueCounts;
  const AColumnName: string; const TrainingTexts: TWebUILabelledTexts);
var
  Sample: TWebUILabelledText;
  Input: TWebUITextInput;
begin
  FLabels := ALabels;
  FColumnName := AColumnName;
  FillChar(FIsUsed, SizeOf(FIsUsed), 0);
  for Sample in TrainingTexts do
    for Input in Sample.Inputs do FIsUsed[Input.Position] := true;
end;

procedure TWebUITextLabeller.AddLayers(IsTrainable: boolean);
begin
  AddLayer(TNNetInput.Create(csWebUILabelInputCount), IsTrainable);
  AddLayer(TNNetFullConnectReLU.Create(csNeuronCount), IsTrainable);
  AddLayer(TNNetFullConnectLinear.Create(Length(FLabels)), IsTrainable);
  // 1: the layer passes on the gradient of the cross entropy.
  AddLayer(TNNetSoftMax.Create(1), IsTrainable);
end;

function LabelsJSON(const Labels: TWebUIValueCounts): TJSONArray;
var
  LabelCount: TWebUIValueCount;
begin
  Result := TJSONArray.Create;
  for LabelCount in Labels do
    Result.Add(TJSONObject.Create(['name', LabelCount.Text, 'rows',
      LabelCount.RowCount]));
end;

function TWebUITextLabeller.EncoderText(): string;
var
  Encoder: TJSONObject;
  UsedInputs: string;
  Position: integer;
begin
  UsedInputs := StringOfChar('0', csWebUILabelInputCount);
  for Position := 0 to High(FIsUsed) do
    if FIsUsed[Position] then UsedInputs[Position + 1] := '1';
  Encoder := TJSONObject.Create(['version', csEncoderVersion, 'network_md5',
    FNetworkMD5, 'label_column', FColumnName, 'labels', LabelsJSON(FLabels),
    'used_inputs', UsedInputs]);
  try
    Result := Encoder.AsJSON;
  finally
    Encoder.Free;
  end;
end;

procedure TWebUITextLabeller.ReadEncoder(const Text: string);
var
  Encoder: TJSONData;
  LabelItems: TJSONArray;
  UsedInputs: string;
  ItemPos: integer;
begin
  Encoder := GetJSON(Text);
  try
    if not (Encoder is TJSONObject) or
      (TJSONObject(Encoder).Integers['version'] <> csEncoderVersion) then
      raise Exception.Create('another version');
    FNetworkMD5 := TJSONObject(Encoder).Strings['network_md5'];
    FColumnName := TJSONObject(Encoder).Strings['label_column'];
    LabelItems := TJSONObject(Encoder).Arrays['labels'];
    UsedInputs := TJSONObject(Encoder).Strings['used_inputs'];
    // Before LoadNetwork makes a network of this many outputs.
    if (LabelItems.Count < 2) or (LabelItems.Count > csWebUILabelMaxLabels) or
      (Length(UsedInputs) <> csWebUILabelInputCount) then
      raise Exception.Create('the encoder file is damaged');
    SetLength(FLabels, LabelItems.Count);
    for ItemPos := 0 to LabelItems.Count - 1 do
    begin
      FLabels[ItemPos].Text := LabelItems.Objects[ItemPos].Strings['name'];
      FLabels[ItemPos].RowCount := LabelItems.Objects[ItemPos].Integers['rows'];
    end;
    for ItemPos := 0 to High(FIsUsed) do
      FIsUsed[ItemPos] := UsedInputs[ItemPos + 1] = '1';
  finally
    Encoder.Free;
  end;
end;

function TWebUITextLabeller.FillInput(const Inputs: TWebUITextInputs;
  Volume: TNNetVolume): boolean;
var
  Input: TWebUITextInput;
begin
  Result := false;
  Volume.ReSize(csWebUILabelInputCount, 1, 1);
  Volume.Fill(0);
  for Input in Inputs do
    // The weights of an input that no training text used are random.
    if FIsUsed[Input.Position] then
    begin
      Volume.FData[Input.Position] := csInputScale * Input.Value;
      Result := true;
    end;
end;

function TWebUITextLabeller.ScoresOf(const Inputs: TWebUITextInputs):
  TWebUILabelScores;
var
  IsKnown: boolean;
  ScorePos, LabelPos: integer;
begin
  Result := nil;
  SetLength(Result, Min(csWebUILabelMaxScores, Length(FLabels)));
  IsKnown := FillInput(Inputs, FInput);
  LabelPos := ComputeAnswer();
  for ScorePos := 0 to High(Result) do
  begin
    if ScorePos > 0 then LabelPos := FOutput.GetClass();
    Result[ScorePos].Name := FLabels[LabelPos].Text;
    Result[ScorePos].Confidence := 0;
    if IsKnown then Result[ScorePos].Confidence := FOutput.FData[LabelPos];
    // GetClass then finds the next one; a probability is never below 0.
    FOutput.FData[LabelPos] := -1;
  end;
end;

{ TWebUITextLabelsFit }

constructor TWebUITextLabelsFit.Create(ALabeller: TWebUITextLabeller;
  const ATraining, AStopping: TWebUILabelledTexts);
begin
  inherited Create();
  FLabeller := ALabeller;
  FTraining := ATraining;
  FStopping := AStopping;
  EnableClasses();
end;

procedure TWebUITextLabelsFit.LoadSample(const Sample: TWebUILabelledText;
  pInput, pOutput: TNNetVolume);
begin
  FLabeller.FillInput(Sample.Inputs, pInput);
  SetClassOutput(Sample.LabelPos, Length(FLabeller.Labels), pOutput);
end;

procedure TWebUITextLabelsFit.LoadTrainingSample(SamplePos: integer;
  pInput, pOutput: TNNetVolume);
begin
  LoadSample(FTraining[SamplePos], pInput, pOutput);
end;

procedure TWebUITextLabelsFit.LoadStoppingSample(SamplePos: integer;
  pInput, pOutput: TNNetVolume);
begin
  LoadSample(FStopping[SamplePos], pInput, pOutput);
end;

{ TWebUITextLabelsJob }

constructor TWebUITextLabelsJob.Create(AStore: TWebUIOutputStore;
  const ATable: TWebUILabelTable; ASettings: TJSONObject; AStepDelayMs: integer);
var
  LabelTitle: string;
begin
  LabelTitle := ColumnTitle(ATable.Source, ATable.LabelColumn);
  inherited Create(csWebUITextLabelsKind, WebUIJobTitle('Label', LabelTitle),
    AStore, ASettings, csWebUISavedTableExtension, AStepDelayMs);
  FTable := ATable;
  Settings.Add('column', ComparedColumnTitle(FTable.Source));
  Settings.Add('label_column', LabelTitle);
  Settings.Add('source', TJSONObject.Create(['kind', 'upload', 'name',
    FTable.Source.SourceName]));
  FDoingText := 'labelling the texts';
  FSmallerText := 'Use fewer rows or shorter texts.';
end;

destructor TWebUITextLabelsJob.Destroy;
begin
  FLabeller.Free;
  inherited Destroy;
end;

procedure TWebUITextLabelsJob.Finished();
begin
  // The job list keeps finished jobs.
  FTable := Default(TWebUILabelTable);
  FreeAndNil(FLabeller);
  inherited Finished();
end;

function TWebUITextLabelsJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The texts were not labelled (' + Reason + '). Use other rows or' +
    ' another column, then try again.';
end;

procedure TWebUITextLabelsJob.ReportRow(RowPos, RowCount: integer;
  const Doing: string);
begin
  if RowPos mod csReportRows <> 0 then exit;
  CheckCancelled();
  ReportProgress(-1, 0, 0, Format('%s: %s of %s', [Doing, CountText(RowPos),
    CountText(RowCount)]));
end;

procedure TWebUITextLabelsJob.FillAndSave(const FileName: string;
  Info: TJSONObject);
var
  Table: TJSONObject;
  RowsJSON, Filled, Confidences: TJSONArray;
  RowPos, RowCount, BlankCount: integer;
  Best: TWebUILabelScore;
begin
  RowCount := Length(FTable.Labels);
  BlankCount := 0;
  Table := TJSONObject.Create(['version', csWebUISavedTableVersion, 'name',
    FTable.Source.SourceName, 'columns', StringArrayJSON(FTable.Source.Columns),
    'column', FTable.Source.Column, 'label_column', FTable.LabelColumn, 'labels',
    LabelsJSON(FLabeller.Labels)]);
  try
    Filled := TJSONArray.Create;
    Confidences := TJSONArray.Create;
    RowsJSON := TJSONArray(GetJSON(FTable.Source.RowsText));
    Table.Add('rows', RowsJSON);
    Table.Add('filled', Filled);
    Table.Add('confidence', Confidences);
    for RowPos := 0 to RowCount - 1 do
    begin
      ReportRow(RowPos, RowCount, 'Labelling the rows');
      if FTable.IsColumnAdded then RowsJSON.Arrays[RowPos].Add('');
      if IsBlankText(FTable.Source.Texts[RowPos]) then
      begin
        Inc(BlankCount);
        continue;
      end;
      if FTable.Labels[RowPos] <> '' then continue;
      Best := FLabeller.ScoresOf(TextInputsOf(FTable.Source.Texts[RowPos]))[0];
      RowsJSON.Arrays[RowPos].Strings[FTable.LabelColumn] := Best.Name;
      Filled.Add(RowPos);
      Confidences.Add(RoundedNumberJSON(Best.Confidence, 4));
    end;
    ReportProgress(-1, 0, 0, 'Saving the table');
    CheckCancelled();
    SaveTextFile(FileName, Table.AsJSON);
    Info.Add('row_count', RowCount);
    Info.Add('filled_count', Filled.Count);
    Info.Add('no_text_count', BlankCount);
    Info.Add('preview', ColumnTitle(FTable.Source, FTable.LabelColumn));
  finally
    Table.Free;
  end;
end;

{ TWebUITextLabelsTrainingJob }

constructor TWebUITextLabelsTrainingJob.Create(AStore: TWebUIOutputStore;
  const ATable: TWebUILabelTable; const ALabels: TWebUIValueCounts;
  const ALeftOutLabels: TStringArray; AStepDelayMs: integer);
begin
  inherited Create(AStore, ATable, TJSONObject.Create(), AStepDelayMs);
  FLabels := ALabels;
  FLeftOutLabels := ALeftOutLabels;
end;

// Of the row's label in FLabels; -1: the row is not learned.
function TWebUITextLabelsTrainingJob.LabelPosition(RowPos: integer): integer;
begin
  Result := -1;
  if (FTable.Labels[RowPos] = '') or
    IsBlankText(FTable.Source.Texts[RowPos]) then exit;
  Result := High(FLabels);
  while (Result >= 0) and (FLabels[Result].Text <> FTable.Labels[RowPos]) do
    Dec(Result);
end;

procedure TWebUITextLabelsTrainingJob.SplitRows(out TrainingRows, StoppingRows,
  HeldOutRows: TIntegerDynArray);
var
  RowPos, LabelPos, PartCount: integer;
  TakenCounts: TIntegerDynArray;       // per label

  procedure AddTo(var Rows: TIntegerDynArray);
  begin
    Insert(RowPos, Rows, Length(Rows));
  end;

begin
  TrainingRows := nil;
  StoppingRows := nil;
  HeldOutRows := nil;
  TakenCounts := nil;
  SetLength(TakenCounts, Length(FLabels));
  for RowPos in ShuffledPositions(Length(FTable.Labels),
    csWebUISmallNetworkSeed) do
  begin
    LabelPos := LabelPosition(RowPos);
    if LabelPos < 0 then continue;
    PartCount := Max(1, Round(FLabels[LabelPos].RowCount * csHeldOutShare));
    if TakenCounts[LabelPos] < PartCount then AddTo(HeldOutRows)
    else if TakenCounts[LabelPos] < 2 * PartCount then AddTo(StoppingRows)
    else AddTo(TrainingRows);
    Inc(TakenCounts[LabelPos]);
  end;
end;

function TWebUITextLabelsTrainingJob.EncodeRows(
  const RowPositions: TIntegerDynArray): TWebUILabelledTexts;
var
  SamplePos: integer;
begin
  Result := nil;
  SetLength(Result, Length(RowPositions));
  for SamplePos := 0 to High(Result) do
  begin
    ReportRow(SamplePos, Length(Result), 'Reading the texts');
    Result[SamplePos].Inputs := TextInputsOf(FTable.Source.Texts[
      RowPositions[SamplePos]]);
    Result[SamplePos].LabelPos := LabelPosition(RowPositions[SamplePos]);
  end;
end;

procedure TWebUITextLabelsTrainingJob.Measure(
  const HeldOutRows: TIntegerDynArray; TrainingCount: integer; Info: TJSONObject);
var
  Expected, Found: string;
  SamplePos, RightCount, BaselineCount: integer;
  Advantages: array of double;
begin
  Advantages := nil;
  SetLength(Advantages, Length(HeldOutRows));
  RightCount := 0;
  BaselineCount := 0;
  for SamplePos := 0 to High(HeldOutRows) do
  begin
    ReportRow(SamplePos, Length(HeldOutRows), 'Checking the labels');
    Expected := FTable.Labels[HeldOutRows[SamplePos]];
    Found := FLabeller.ScoresOf(TextInputsOf(FTable.Source.Texts[
      HeldOutRows[SamplePos]]))[0].Name;
    Inc(RightCount, Ord(Found = Expected));
    // The commonest label is the first one.
    Inc(BaselineCount, Ord(FLabels[0].Text = Expected));
    Advantages[SamplePos] := Ord(Found = Expected) - Ord(FLabels[0].Text =
      Expected);
  end;
  AddPredictorQuality(Info, csWebUIPredictColumnTypeNames[wpcCategory],
    RightCount / Length(HeldOutRows), BaselineCount / Length(HeldOutRows),
    FLabels[0].Text, Advantages, TrainingCount, FLeftOutLabels);
end;

function TWebUITextLabelsTrainingJob.RepeatedCount(const HeldOutRows,
  LearnedRows: TIntegerDynArray): integer;
var
  LearnedTexts: TStringList;
  RowPos, SamplePos: integer;
begin
  Result := 0;
  LearnedTexts := TStringList.Create;
  try
    LearnedTexts.CaseSensitive := true;
    LearnedTexts.UseLocale := false;
    for SamplePos := 0 to High(LearnedRows) do
    begin
      ReportRow(SamplePos, Length(LearnedRows), 'Looking for repeated texts');
      LearnedTexts.Add(ComparableText(FTable.Source.Texts[LearnedRows[SamplePos]],
        false));
    end;
    LearnedTexts.Sorted := true;
    for RowPos in HeldOutRows do
      if LearnedTexts.IndexOf(ComparableText(FTable.Source.Texts[RowPos],
        false)) >= 0 then Inc(Result);
  finally
    LearnedTexts.Free;
  end;
end;

procedure TWebUITextLabelsTrainingJob.WriteOutput(const FileName: string;
  Info: TJSONObject);
var
  TrainingRows, StoppingRows, HeldOutRows: TIntegerDynArray;
  TrainingTexts: TWebUILabelledTexts;
begin
  SplitRows(TrainingRows, StoppingRows, HeldOutRows);
  TrainingTexts := EncodeRows(TrainingRows);
  FLabeller := TWebUITextLabeller.Create;
  FLabeller.LearnEncoder(FLabels, FTable.Source.Columns[FTable.LabelColumn],
    TrainingTexts);
  BuildWithFixedSeed(@FLabeller.BuildNetwork);
  Train(TWebUITextLabelsFit.Create(FLabeller, TrainingTexts,
    EncodeRows(StoppingRows)), FLabeller.Network, Length(TrainingRows),
    Length(StoppingRows), EnsureRange(csTrainingSamples div Length(TrainingRows),
    csMinEpochs, csMaxEpochs), csLeastLossGain);
  CheckCancelled();
  // The stored network is the one that is measured and labels the table.
  StorePredictor(FLabeller);
  Measure(HeldOutRows, Length(TrainingRows), Info);
  // The stopping rows chose the weights, so they count as learned.
  Info.Add('held_out_repeated_rows', RepeatedCount(HeldOutRows,
    Concat(TrainingRows, StoppingRows)));
  FillAndSave(FileName, Info);
end;

{ TWebUITextLabelsFillJob }

constructor TWebUITextLabelsFillJob.Create(AStore: TWebUIOutputStore;
  const ATable: TWebUILabelTable; ALabeller: TWebUITextLabeller;
  PredictorItem: TJSONObject; AStepDelayMs: integer);
begin
  inherited Create(AStore, ATable, TJSONObject.Create(['predictor',
    PredictorSettingJSON(PredictorItem)]), AStepDelayMs);
  FLabeller := ALabeller;
  FPredictorInfo := TJSONObject(PredictorItem.Objects['info'].Clone);
end;

destructor TWebUITextLabelsFillJob.Destroy;
begin
  FPredictorInfo.Free;
  inherited Destroy;
end;

procedure TWebUITextLabelsFillJob.WriteOutput(const FileName: string;
  Info: TJSONObject);
begin
  CopyPredictorQuality(FPredictorInfo, Info);
  ReportStep(-1, 0, 0, 'Labelling the rows');
  FillAndSave(FileName, Info);
end;

{ The request }

// The name for a new column of Columns: Name, "Label" without one, with a number
// when another column has it.
function NewColumnName(const Name: string; const Columns: TStringArray): string;
var
  Stem: string;
  Number: integer;
begin
  Stem := WithoutOuterSpaces(Name);
  if Stem = '' then Stem := 'Label';
  Result := Stem;
  Number := 2;
  while IsStringInList(Result, Columns) do
  begin
    Result := Format('%s (%d)', [Stem, Number]);
    Inc(Number);
  end;
end;

// Reads a request with a table; false with the refusal. AddedColumn: the name
// of the labels' column that "label_column" null adds; '' refuses null.
function CheckLabelTable(RequestObject: TJSONObject; HasMathError: boolean;
  const AddedColumn: string; out Table: TWebUILabelTable; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  Node: TJSONData;
  RowPos: integer;
  Rows: TJSONArray;

  function Refuse(const Code, Text: string): boolean;
  begin
    Result := WebUIRefuse(400, Code, Text, Status, ErrorCode, ErrorText);
  end;

begin
  Table := Default(TWebUILabelTable);
  if HasMathError then
    Exit(Refuse('column_invalid', 'A number of the request is too large.'));
  if not CheckComparedTable(RequestObject, csTableFields, false,
    LabelTableRule(), Table.Source, Status, ErrorCode, ErrorText) then
    Exit(false);
  SetLength(Table.Labels, Length(Table.Source.Texts));
  Node := FindRequestValue(RequestObject, 'label_column');
  Table.IsColumnAdded := (Node = nil) and (AddedColumn <> '');
  if Table.IsColumnAdded then
  begin
    Table.LabelColumn := Length(Table.Source.Columns);
    Insert(NewColumnName(AddedColumn, Table.Source.Columns),
      Table.Source.Columns, Table.LabelColumn);
    Exit(true);
  end;
  if not IsWebUINumberIn(Node, 0, High(Table.Source.Columns), true) or
    (Node.AsInteger = Table.Source.Column) then
    Exit(Refuse('label_column_invalid', Format('"label_column" must be the' +
      ' position of the column with the labels, 0 to %d, and not the one with' +
      ' the texts.', [High(Table.Source.Columns)])));
  Table.LabelColumn := Node.AsInteger;
  Rows := RequestObject.Arrays['rows'];
  for RowPos := 0 to High(Table.Labels) do
    Table.Labels[RowPos] := WithoutOuterSpaces(Rows.Arrays[RowPos].Strings[
      Table.LabelColumn]);
  Result := true;
end;

// Whether the labels can be learned: enough rows and labels. LeftOutLabels:
// those with too few rows.
function CheckLabels(const Table: TWebUILabelTable; out Labels: TWebUIValueCounts;
  out LeftOutLabels: TStringArray; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  Learnable: TStringArray;
  LabelCount: TWebUIValueCount;
  Counts: TWebUIValueCounts;
  RowPos, RowCount: integer;
  Title: string;

  function Refuse(const Code, Text: string): boolean;
  begin
    Result := WebUIRefuse(400, Code, Text, Status, ErrorCode, ErrorText);
  end;

begin
  Labels := nil;
  LeftOutLabels := nil;
  Title := ColumnTitle(Table.Source, Table.LabelColumn);
  Learnable := Copy(Table.Labels, 0, Length(Table.Labels));
  for RowPos := 0 to High(Learnable) do
  begin
    if CodePointCount(Learnable[RowPos]) > csWebUILabelMaxLabelChars then
      Exit(Refuse(csLabelsInvalid, Format('Row %d: the label is longer than %d' +
        ' characters. Shorten it, or choose another column.', [RowPos + 1,
        csWebUILabelMaxLabelChars])));
    if IsBlankText(Table.Source.Texts[RowPos]) then Learnable[RowPos] := '';
  end;
  Counts := CountValues(Learnable, csWebUILabelMaxLabels + 1);
  if Length(Counts) > csWebUILabelMaxLabels then
    Exit(Refuse(csLabelsInvalid, Format('The column "%s" has more than %d' +
      ' different labels. Choose another column.', [Title,
      csWebUILabelMaxLabels])));
  RowCount := 0;
  for LabelCount in Counts do
    if LabelCount.RowCount >= csWebUILabelMinLabelRows then
    begin
      Insert(LabelCount, Labels, Length(Labels));
      Inc(RowCount, LabelCount.RowCount);
    end
    else Insert(LabelCount.Text, LeftOutLabels, Length(LeftOutLabels));
  if RowCount < csWebUILabelMinLabelledRows then
    Exit(Refuse('too_few_rows', Format('Only %d rows have a text and a label to' +
      ' learn from in the column "%s"; at least %d are needed. A label that' +
      ' fewer than %d rows have does not count.', [RowCount, Title,
      csWebUILabelMinLabelledRows, csWebUILabelMinLabelRows])));
  if Length(Labels) < 2 then
    Exit(Refuse(csLabelsInvalid, Format('Only one label of the column "%s" is in' +
      ' %d or more rows. Label more rows, or choose another column.', [Title,
      csWebUILabelMinLabelRows])));
  Result := true;
end;

{ TWebUILabelTextsFeature }

constructor TWebUILabelTextsFeature.Create(AStore: TWebUIOutputStore);
begin
  inherited Create(AStore, csWebUITextLabelsKind, 'label_jobs_busy',
    'The texts of another table are being labelled. Wait until that is done, or' +
    ' stop it, then try again.');
end;

procedure TWebUILabelTextsFeature.RegisterRoutes();
var
  Rule: TWebUIBodyRule;
begin
  Rule := TableBodyRule(csWebUIDuplicatesMaxBodyBytes, 'Leave out columns or rows');
  Handler.AddRoute('GET', csWebUILabelTextsPath, @HandleLimits);
  Handler.AddRoute('POST', csWebUILabelTextsPath, @HandleLabel, Rule);
  Handler.AddRoute('POST', csWebUILabelTextsPath + '/', @HandleWithPredictor,
    Rule);
end;

procedure TWebUILabelTextsFeature.HandleLimits(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
var
  Limits: TJSONObject;
begin
  Limits := TableLimitsJSON(LabelTableRule());
  Limits.Add('max_labels', csWebUILabelMaxLabels);
  Limits.Add('max_label_chars', csWebUILabelMaxLabelChars);
  Limits.Add('min_labelled_rows', csWebUILabelMinLabelledRows);
  Limits.Add('min_label_rows', csWebUILabelMinLabelRows);
  SendJSONWithTime(AResponse, 200, 'limits', Limits);
end;

function TWebUILabelTextsFeature.CreateTrainingJob(RequestObject: TJSONObject;
  out Status: integer; out ErrorCode, ErrorText: string): TWebUIJob;
var
  Table: TWebUILabelTable;
  Labels: TWebUIValueCounts;
  LeftOutLabels: TStringArray;
begin
  Result := nil;
  if CheckLabelTable(RequestObject, HasPendingMathError(), '', Table, Status,
    ErrorCode, ErrorText) and CheckLabels(Table, Labels, LeftOutLabels, Status,
    ErrorCode, ErrorText) then
    Result := TWebUITextLabelsTrainingJob.Create(FStore, Table, Labels,
      LeftOutLabels, Handler.Options.TestStepDelayMs);
end;

function TWebUILabelTextsFeature.CreateFillJob(const Id: string;
  RequestObject: TJSONObject; out Status: integer;
  out ErrorCode, ErrorText: string): TWebUIJob;
var
  Item: TJSONObject;
  Predictor: TWebUIStoredPredictor;
  Table: TWebUILabelTable;
  HasMathError: boolean;
begin
  Result := nil;
  HasMathError := HasPendingMathError();
  if not ReadStoredPredictor(Id, TWebUITextLabeller, Item, Predictor, Status,
    ErrorCode, ErrorText) then exit;
  try
    if not CheckLabelTable(RequestObject, HasMathError, NewColumnName(
      TWebUITextLabeller(Predictor).ColumnName, nil), Table, Status, ErrorCode,
      ErrorText) then exit;
    Result := TWebUITextLabelsFillJob.Create(FStore, Table,
      TWebUITextLabeller(Predictor), Item, Handler.Options.TestStepDelayMs);
  finally
    if Result = nil then Predictor.Free;
    Item.Free;
  end;
end;

function TWebUILabelTextsFeature.CreateTryAnswer(const Id: string;
  RequestObject: TJSONObject; out Status: integer;
  out ErrorCode, ErrorText: string): TJSONObject;
var
  Item: TJSONObject;
  Predictor: TWebUIStoredPredictor;
  Scores: TWebUILabelScores;
  Score: TWebUILabelScore;
  ScoresJSON: TJSONArray;
  Node: TJSONData;
  Text, UnknownField: string;
begin
  Result := nil;
  if not ReadStoredPredictor(Id, TWebUITextLabeller, Item, Predictor, Status,
    ErrorCode, ErrorText) then exit;
  Item.Free;
  try
    UnknownField := FirstUnknownField(RequestObject, csTryFields);
    if UnknownField <> '' then
    begin
      WebUIRefuse(400, 'unknown_field', Format('"%s" is not a field of this' +
        ' request. Leave it out.', [UnknownField]), Status, ErrorCode, ErrorText);
      exit;
    end;
    Node := FindRequestValue(RequestObject, 'text');
    Text := '';
    if Node is TJSONString then Text := Node.AsString;
    if IsBlankText(Text) or (CodePointCount(Text) > csWebUILabelMaxTextChars) then
    begin
      WebUIRefuse(400, 'text_invalid', Format('"text" must be a text of 1 to %s' +
        ' characters.', [CountText(csWebUILabelMaxTextChars)]), Status, ErrorCode,
        ErrorText);
      exit;
    end;
    try
      Scores := TWebUITextLabeller(Predictor).ScoresOf(TextInputsOf(Text));
    except
      on E: Exception do
      begin
        RefuseMissingPredictor(Status, ErrorCode, ErrorText);
        exit;
      end;
    end;
    ScoresJSON := TJSONArray.Create;
    for Score in Scores do
      ScoresJSON.Add(TJSONObject.Create(['label', Score.Name, 'confidence',
        RoundedNumberJSON(Score.Confidence, 4)]));
    Result := TJSONObject.Create(['answer', Scores[0].Name, 'confidence',
      RoundedNumberJSON(Scores[0].Confidence, 4), 'scores', ScoresJSON]);
  finally
    Predictor.Free;
  end;
end;

procedure TWebUILabelTextsFeature.HandleLabel(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
var
  RequestObject: TJSONObject;
  Job: TWebUIJob;
  Status: integer;
  ErrorCode, ErrorText: string;
begin
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  try
    Job := CreateTrainingJob(RequestObject, Status, ErrorCode, ErrorText);
  finally
    RequestObject.Free;
  end;
  SubmitAndAnswer(AResponse, Job, Status, ErrorCode, ErrorText);
end;

procedure TWebUILabelTextsFeature.HandleWithPredictor(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
var
  RequestObject, Answer: TJSONObject;
  Job: TWebUIJob;
  Status: integer;
  Id, Part, ErrorCode, ErrorText: string;
begin
  Part := 'fill';
  if EndsStr('/try', PathRest) then Part := 'try';
  if not ParseOutputPartPath(ARequest, AResponse, PathRest, Part, Id) or
    not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  Job := nil;
  Answer := nil;
  try
    if Part = 'try' then
      Answer := CreateTryAnswer(Id, RequestObject, Status, ErrorCode, ErrorText)
    else Job := CreateFillJob(Id, RequestObject, Status, ErrorCode, ErrorText);
  finally
    RequestObject.Free;
  end;
  if Answer <> nil then SendJSONWithTime(AResponse, 200, 'prediction', Answer)
  else SubmitAndAnswer(AResponse, Job, Status, ErrorCode, ErrorText);
end;

end.
