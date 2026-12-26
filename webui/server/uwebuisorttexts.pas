unit uwebuisorttexts;

(*
uwebuisorttexts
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

// uwebuisorttexts -- the Sort Texts routes: a compute job puts each text of a
// list into one of the user's categories with a chat model. It generates
// nothing: TAnyJevL0Scorer reads the model's next-token probabilities of the
// category letters. The finished rows become an output (uwebuisavedtables).
//   POST /api/sort-texts       {"model", "categories", "texts", "careful",
//                               "source"}
//   GET  /api/sort-texts       the limits of a request
//   GET  /api/sort-texts/<id>  the finished rows of job id

{$mode objfpc}{$H+}

interface

uses
  SysUtils, SyncObjs, fpjson, fphttpserver, neuralchatengine, neuraldecision, neuralanyjev,
  uwebuihttp, uwebuijobs, uwebuicheckpoints, uwebuisettings, uwebuichat,
  uwebuioutputs, uwebuisavedtables, uwebuitextlists;

const
  csWebUISortTextsPath = '/api/sort-texts';
  csWebUISortTextsJobKind = 'sort_texts';
  csWebUISortMinCategories = 2;
  csWebUISortMaxCategories = csAnyJevMaxChoiceOptions;
  csWebUISortMaxNameChars = 60;
  csWebUISortMaxDescriptionChars = 300;
  // Sort jobs waiting or running at the same time.
  csWebUIMaxActiveSortJobs = 4;

type
  // CategoryPos is -1 for a text the model cannot read whole.
  TWebUISortedText = record
    CategoryPos: integer;
    Confidence: double;       // TDecisionAnswer.Confidence
  end;

  // Sorts Texts into the options of one dqkChoice question, in order.
  TWebUISortTextsJob = class(TWebUISavedTableJob)
  private
    FQuestion: TDecisionQuestion;
    FIsCareful: boolean;
    FStepDelayMs: integer;
    FRows: array of TWebUISortedText;   // one per text
    FTooLongCount: integer;
    // The probabilities of the letters per rotation when the model reads Text.
    function RawByRotation(Scorer: TAnyJevL0Scorer;
      const Text: string): TAnyJevMatrix;
    // Per rotation, what the model prefers when there is no text to sort.
    function ReadPrior(Scorer: TAnyJevL0Scorer): TAnyJevMatrix;
    function SortText(Scorer: TAnyJevL0Scorer; const Prior: TAnyJevMatrix;
      const Text: string): TWebUISortedText;
    procedure AddRow(const Row: TWebUISortedText);
    procedure SortTexts(Engine: TChatEngine);
  protected
    procedure AddRowFields(Row: TJSONObject; RowPos: integer); override;
    procedure FillSavedTable(Table, Settings, Info: TJSONObject); override;
    procedure Execute(); override;
  public
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      ASlot: TWebUICheckpointSlot; AEntry: TWebUICheckpointEntry;
      AEngineSettings: TWebUIEngineSettings; AStore: TWebUIOutputStore;
      const AQuestion: TDecisionQuestion; const ATexts: TStringArray;
      const ASourceText: string; AIsCareful: boolean; AStepDelayMs: integer);
    // The answer of GET /api/sort-texts/<id>; any thread.
    function TableJSON(): TJSONObject;
  end;

  // The Sort Texts routes; the catalogue and the store are not owned.
  TWebUISortTextsFeature = class(TWebUIFeature)
  private
    FCatalogue: TWebUICheckpointCatalogue;
    FStore: TWebUIOutputStore;
    FSubmitLock: TCriticalSection;   // counts the active jobs and adds one
    FBodySlots: TWebUIBodySlots;     // of the POST route
    procedure HandleLimits(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleTable(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleSort(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  public
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      AStore: TWebUIOutputStore);
    destructor Destroy; override;
    procedure RegisterRoutes(); override;
  end;

// The question whose options are the categories; the descriptions may be ''.
function SortTextsQuestion(const Names,
  Descriptions: TStringArray): TDecisionQuestion;

implementation

uses
  Math, LazUTF8, neuralchathttp, neuralhftokenizer;

const
  csSortQuestionText = 'Which category fits this text best?';
  csRequestFields: array[0..4] of string = ('model', 'categories', 'texts',
    'careful', 'source');
  csCategoryFields: array[0..1] of string = ('name', 'description');
  csCategoriesInvalid = 'categories_invalid';

function SortTextsQuestion(const Names,
  Descriptions: TStringArray): TDecisionQuestion;
begin
  Result := Default(TDecisionQuestion);
  Result.Id := 'category';
  Result.Kind := dqkChoice;
  Result.Instructions := csSortQuestionText;
  Result.OptionNames := Copy(Names);
  Result.OptionDescriptions := Copy(Descriptions);
end;

{ TWebUISortTextsJob }

constructor TWebUISortTextsJob.Create(ACatalogue: TWebUICheckpointCatalogue;
  ASlot: TWebUICheckpointSlot; AEntry: TWebUICheckpointEntry;
  AEngineSettings: TWebUIEngineSettings; AStore: TWebUIOutputStore;
  const AQuestion: TDecisionQuestion; const ATexts: TStringArray;
  const ASourceText: string; AIsCareful: boolean; AStepDelayMs: integer);
begin
  inherited Create(csWebUISortTextsJobKind, 'Sort', ACatalogue, ASlot, AEntry,
    AEngineSettings, AStore, ATexts, ASourceText);
  FQuestion := AQuestion;
  FIsCareful := AIsCareful;
  FStepDelayMs := AStepDelayMs;
  SetLength(FRows, Length(FTexts));
  SetResultValue('checkpoint', ModelJSON());
  SetResultValue('careful', TJSONBoolean.Create(FIsCareful));
  SetResultValue('category_count', TJSONIntegerNumber.Create(
    Length(FQuestion.OptionNames)));
  SetResultValue('text_count', TJSONIntegerNumber.Create(Length(FTexts)));
  SetResultValue('row_count', TJSONIntegerNumber.Create(0));
  SetResultValue('too_long_count', TJSONIntegerNumber.Create(0));
end;

function TWebUISortTextsJob.RawByRotation(Scorer: TAnyJevL0Scorer;
  const Text: string): TAnyJevMatrix;
var
  Request: TDecisionRequest;
  Answers: TDecisionAnswers;
  InputTokens, OutputTokens, RotationPos, LetterPos: integer;
begin
  Request := Default(TDecisionRequest);
  Request.State := Text;
  SetLength(Request.Questions, 1);
  Request.Questions[0] := FQuestion;
  Scorer.Score(Request, Answers, InputTokens, OutputTokens);
  Result := Scorer.LastDiagnostics[0].RawByRotation;
  // AnyJevApplyPrior would turn these into an answer without a preference.
  for RotationPos := 0 to High(Result) do
    for LetterPos := 0 to High(Result[RotationPos]) do
      if IsNan(Result[RotationPos][LetterPos]) then
        raise EInvalidOp.Create('not a number');
end;

function TWebUISortTextsJob.ReadPrior(Scorer: TAnyJevL0Scorer): TAnyJevMatrix;
var
  RawOfProbe: array[0..csAnyJevContentFreeProbeCount - 1] of TAnyJevMatrix;
  ProbeRows: TAnyJevMatrix;
  ProbePos, RotationPos: integer;
begin
  for ProbePos := 0 to High(RawOfProbe) do
  begin
    CheckCancelled();
    RawOfProbe[ProbePos] := RawByRotation(Scorer,
      csAnyJevContentFreeProbes[ProbePos]);
  end;
  Result := nil;
  SetLength(Result, Length(RawOfProbe[0]));
  ProbeRows := nil;
  SetLength(ProbeRows, Length(RawOfProbe));
  for RotationPos := 0 to High(Result) do
  begin
    for ProbePos := 0 to High(RawOfProbe) do
      ProbeRows[ProbePos] := RawOfProbe[ProbePos][RotationPos];
    Result[RotationPos] := AnyJevContentFreePrior(ProbeRows);
  end;
end;

function TWebUISortTextsJob.SortText(Scorer: TAnyJevL0Scorer;
  const Prior: TAnyJevMatrix; const Text: string): TWebUISortedText;
var
  Raw: TAnyJevMatrix;
  Answer: TDecisionAnswer;
begin
  Result.CategoryPos := -1;
  Result.Confidence := 0;
  try
    Raw := RawByRotation(Scorer, Text);
  except
    // The categories passed ReadPrior, so only the text is too long.
    on EDecisionUnsupported do exit;
  end;
  Answer := DecisionAnswerFromProbabilities(dqkChoice, AnyJevOptionProbabilities(
    Raw, Prior, Scorer.LastDiagnostics[0].Rotations,
    csAnyJevContentFreePriorStrength));
  Result.CategoryPos := Answer.ChoiceIndex;
  Result.Confidence := Answer.Confidence;
end;

procedure TWebUISortTextsJob.AddRow(const Row: TWebUISortedText);
begin
  FRowsLock.Enter;
  try
    FRows[FRowCount] := Row;
    Inc(FRowCount);
  finally
    FRowsLock.Leave;
  end;
  if Row.CategoryPos < 0 then Inc(FTooLongCount);
  SetResultValue('row_count', TJSONIntegerNumber.Create(FRowCount));
  SetResultValue('too_long_count', TJSONIntegerNumber.Create(FTooLongCount));
end;

procedure TWebUISortTextsJob.SortTexts(Engine: TChatEngine);
var
  Scorer: TAnyJevL0Scorer;
  Prior: TAnyJevMatrix;
  TextPos, MaxRotations: integer;
begin
  MaxRotations := 1;
  if FIsCareful then MaxRotations := 0;   // every shift of the categories
  // Without a prior of its own: ReadPrior reads the probes once for all texts.
  Scorer := TAnyJevL0Scorer.Create(Engine, FEntry.Name, ajlL0, ajpNone,
    MaxRotations);
  try
    ReportProgress(-1, 0, 0, 'Reading the categories');
    try
      Prior := ReadPrior(Scorer);
    except
      on EAnyJevLabelTokenError do
        raise EWebUIOutputError.Create(Format('%s cannot be used to sort texts.' +
          ' Choose another chat model.', [FEntry.Name]));
      on EDecisionUnsupported do
        raise EWebUIOutputError.Create(Format('The categories are too long for' +
          ' %s. Shorten the descriptions.', [FEntry.Name]));
    end;
    for TextPos := 0 to High(FTexts) do
    begin
      CheckCancelled();
      ReportProgress(TextPos / Length(FTexts), TextPos + 1, Length(FTexts),
        Format('Text %d of %d', [TextPos + 1, Length(FTexts)]));
      if FStepDelayMs > 0 then Sleep(FStepDelayMs);
      AddRow(SortText(Scorer, Prior, FTexts[TextPos]));
    end;
  finally
    Scorer.Free;
  end;
end;

procedure TWebUISortTextsJob.Execute();
var
  Engine: TChatEngine;
begin
  Engine := EnsureEngine();
  CheckCancelled();
  SetResultValue('stage', TJSONString.Create('generating'));
  try
    // Stops inside a long text, between two prefill windows.
    Engine.OnPrefillStep := @CheckCancelled;
    try
      try
        SortTexts(Engine);
      except
        on EOutOfMemory do
          raise EWebUIOutputError.Create('The server ran out of memory while' +
            ' sorting the texts. Free some memory or choose a smaller model.');
        on EMathError do
          raise EWebUIOutputError.Create(Format('%s answers with numbers that are' +
            ' not valid. Choose another chat model.', [FEntry.Name]));
      end;
    finally
      // The engine outlives the job.
      Engine.OnPrefillStep := nil;
    end;
    // Every text has its row, so a Stop from here on changes nothing.
    EndCancel();
  finally
    SaveTable();
  end;
end;

function TWebUISortTextsJob.TableJSON(): TJSONObject;
var
  RowCount: integer;
begin
  // The state first: a finished job adds no rows after it was read.
  Result := TJSONObject.Create(['now_ms', WebUIUnixMs(), 'state',
    csWebUIJobStateNames[State], 'model', ModelJSON(), 'careful', FIsCareful,
    'categories', StringArrayJSON(FQuestion.OptionNames), 'text_count',
    Length(FTexts)]);
  Result.Add('rows', RowsJSON(0, RowCount));
  AddSource(Result);
end;

procedure TWebUISortTextsJob.AddRowFields(Row: TJSONObject; RowPos: integer);
begin
  if FRows[RowPos].CategoryPos < 0 then
  begin
    Row.Add('category', TJSONNull.Create);
    Row.Add('confidence', TJSONNull.Create);
    Row.Add('problem', 'too_long');
  end
  else
  begin
    Row.Add('category', FRows[RowPos].CategoryPos);
    Row.Add('confidence', RoundedNumberJSON(FRows[RowPos].Confidence, 4));
    Row.Add('problem', '');
  end;
end;

procedure TWebUISortTextsJob.FillSavedTable(Table, Settings, Info: TJSONObject);
var
  Categories: TJSONArray;
  CategoryPos: integer;
begin
  Table.Add('careful', FIsCareful);
  Table.Add('categories', StringArrayJSON(FQuestion.OptionNames));
  Table.Add('descriptions', StringArrayJSON(FQuestion.OptionDescriptions));
  Settings.Add('careful', FIsCareful);
  Categories := TJSONArray.Create;
  Settings.Add('categories', Categories);
  for CategoryPos := 0 to High(FQuestion.OptionNames) do
    Categories.Add(TJSONObject.Create(['name',
      FQuestion.OptionNames[CategoryPos], 'description',
      FQuestion.OptionDescriptions[CategoryPos]]));
  Info.Add('too_long_count', FTooLongCount);
end;

{ TWebUISortTextsFeature }

constructor TWebUISortTextsFeature.Create(ACatalogue: TWebUICheckpointCatalogue;
  AStore: TWebUIOutputStore);
begin
  inherited Create;
  FCatalogue := ACatalogue;
  FStore := AStore;
  FSubmitLock := TCriticalSection.Create;
  FBodySlots := TWebUIBodySlots.Create(csWebUIListMaxBodies);
end;

destructor TWebUISortTextsFeature.Destroy;
begin
  FBodySlots.Free;
  FSubmitLock.Free;
  inherited Destroy;
end;

procedure TWebUISortTextsFeature.RegisterRoutes();
begin
  Handler.AddRoute('GET', csWebUISortTextsPath, @HandleLimits);
  Handler.AddRoute('POST', csWebUISortTextsPath, @HandleSort,
    WebUIListBodyRule(FBodySlots));
  Handler.AddRoute('GET', csWebUISortTextsPath + '/', @HandleTable);
end;

procedure TWebUISortTextsFeature.HandleLimits(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  Limits: TJSONObject;
begin
  Limits := TJSONObject.Create([
    'min_categories', csWebUISortMinCategories,
    'max_categories', csWebUISortMaxCategories,
    'max_name_chars', csWebUISortMaxNameChars,
    'max_description_chars', csWebUISortMaxDescriptionChars]);
  AddListLimits(Limits);
  SendJSONWithTime(AResponse, 200, 'limits', Limits);
end;

procedure TWebUISortTextsFeature.HandleTable(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  Job: TWebUIJob;
  Table: TJSONObject;
begin
  Job := nil;
  Table := nil;
  if IsDecimalDigits(PathRest, 9) then
    Job := Handler.JobSystem.Jobs.FindById(StrToInt(PathRest));
  if Job <> nil then
  try
    if Job is TWebUISortTextsJob then
      Table := TWebUISortTextsJob(Job).TableJSON();
  finally
    Job.Release();
  end;
  if Table = nil then
    SendError(AResponse, 404, 'This table is no longer on the server. Sort the' +
      ' texts again.', 'sort_unknown')
  else SendJSON(AResponse, 200, Table);
end;

// Reads "categories" into Question; '' or what to correct.
function CategoriesProblem(Node: TJSONData; out Question: TDecisionQuestion): string;
var
  Categories: TJSONArray;
  Category: TJSONObject;
  NameNode, DescriptionNode: TJSONData;
  Names, Descriptions, OptionTexts: TStringArray;
  CategoryPos, OtherPos: integer;
  Name, Description: string;
begin
  Question := Default(TDecisionQuestion);
  if not (Node is TJSONArray) or (Node.Count < csWebUISortMinCategories) or
    (Node.Count > csWebUISortMaxCategories) then
    Exit(Format('Enter %d to %d categories.', [csWebUISortMinCategories,
      csWebUISortMaxCategories]));
  Categories := TJSONArray(Node);
  Names := nil;
  Descriptions := nil;
  OptionTexts := nil;
  SetLength(Names, Categories.Count);
  SetLength(Descriptions, Categories.Count);
  SetLength(OptionTexts, Categories.Count);
  for CategoryPos := 0 to Categories.Count - 1 do
  begin
    if not (Categories.Items[CategoryPos] is TJSONObject) then
      Exit(Format('Category %d must be an object with "name" and, if you like,' +
        ' "description".', [CategoryPos + 1]));
    Category := Categories.Objects[CategoryPos];
    Name := FirstUnknownField(Category, csCategoryFields);
    if Name <> '' then
      Exit(Format('"%s" is not a field of category %d. Leave it out.', [Name,
        CategoryPos + 1]));
    NameNode := FindRequestValue(Category, 'name');
    DescriptionNode := FindRequestValue(Category, 'description');
    Name := '';
    if NameNode is TJSONString then Name := Trim(NameNode.AsString);
    if Name = '' then
      Exit(Format('Category %d has no name. Type one, or remove the category.',
        [CategoryPos + 1]));
    if CodePointCount(Name) > csWebUISortMaxNameChars then
      Exit(Format('The name of category %d is longer than %d characters.' +
        ' Shorten it.', [CategoryPos + 1, csWebUISortMaxNameChars]));
    if not IsWebUIDisplayText(Name, csWebUISortMaxNameChars) then
      Exit(Format('The name of category %d has a line break, a control character' +
        ' or a text-direction mark. Type the name again.', [CategoryPos + 1]));
    for OtherPos := 0 to CategoryPos - 1 do
      if UTF8LowerCase(Names[OtherPos]) = UTF8LowerCase(Name) then
        Exit(Format('Two categories have the name "%s". Give each category its' +
          ' own name.', [Name]));
    if (DescriptionNode <> nil) and not (DescriptionNode is TJSONString) then
      Exit(Format('The description of "%s" must be a text.', [Name]));
    Description := '';
    if DescriptionNode <> nil then Description := Trim(DescriptionNode.AsString);
    if CodePointCount(Description) > csWebUISortMaxDescriptionChars then
      Exit(Format('The description of "%s" is longer than %d characters.' +
        ' Shorten it.', [Name, csWebUISortMaxDescriptionChars]));
    if (Description <> '') and
      not IsWebUIDisplayText(Description, csWebUISortMaxDescriptionChars) then
      Exit(Format('The description of "%s" has a line break, a control character' +
        ' or a text-direction mark. Type it again.', [Name]));
    Names[CategoryPos] := Name;
    Descriptions[CategoryPos] := Description;
    // AnyJevQuestionParts refuses equal texts, which the model cannot tell apart.
    OptionTexts[CategoryPos] := RewriteSpecialTokenStrings(DecisionOptionText(
      Name, Description));
    for OtherPos := 0 to CategoryPos - 1 do
      if OptionTexts[OtherPos] = OptionTexts[CategoryPos] then
        Exit(Format('The categories "%s" and "%s" read the same to the model.' +
          ' Change a name or a description.', [Names[OtherPos], Name]));
  end;
  Question := SortTextsQuestion(Names, Descriptions);
  Result := '';
end;

procedure TWebUISortTextsFeature.HandleSort(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  RequestObject, Snapshot: TJSONObject;
  Entry: TWebUICheckpointEntry;
  Question: TDecisionQuestion;
  Texts: TStringArray;
  SourceText: string;
  IsCareful, IsAccepted: boolean;
  Job: TWebUIJob;

  // False after it sent the refusal.
  function CheckRequest(): boolean;
  var
    ModelNode, CarefulNode: TJSONData;
    ModelId, ErrorCode, ErrorText: string;
  begin
    ModelNode := FindRequestValue(RequestObject, 'model');
    CarefulNode := FindRequestValue(RequestObject, 'careful');
    IsCareful := false;
    ModelId := '';
    ErrorCode := 'unknown_field';
    ErrorText := FirstUnknownField(RequestObject, csRequestFields);
    if ErrorText <> '' then
      ErrorText := Format('"%s" is not a field of this request. Leave it out.',
        [ErrorText])
    else if (ModelNode <> nil) and not (ModelNode is TJSONString) then
    begin
      ErrorCode := 'invalid_model';
      ErrorText := '"model" must be the id of a chat model.';
    end
    else if (CarefulNode <> nil) and not (CarefulNode is TJSONBoolean) then
    begin
      ErrorCode := 'careful_invalid';
      ErrorText := '"careful" must be true or false.';
    end
    else
    begin
      if ModelNode <> nil then ModelId := ModelNode.AsString;
      if CarefulNode <> nil then IsCareful := CarefulNode.AsBoolean;
      ErrorCode := csCategoriesInvalid;
      ErrorText := CategoriesProblem(FindRequestValue(RequestObject,
        'categories'), Question);
      if ErrorText = '' then
      begin
        ErrorCode := csWebUITextsInvalid;
        ErrorText := TextsProblem(FindRequestValue(RequestObject, 'texts'),
          'sort', 'sorted', Texts);
      end;
      if ErrorText = '' then
      begin
        ErrorCode := csWebUISourceInvalid;
        ErrorText := SourceProblem(FindRequestValue(RequestObject, 'source'),
          Length(Texts), SourceText);
      end;
    end;
    if ErrorText <> '' then
    begin
      SendError(AResponse, 400, ErrorText, ErrorCode);
      Exit(false);
    end;
    Result := FindWebUIChatEntry(FCatalogue, Handler.JobSystem.CheckpointSlot,
      ModelId, AResponse, Entry);
  end;

begin
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  try
    IsAccepted := CheckRequest();
  finally
    RequestObject.Free;
  end;
  if not IsAccepted then exit;
  Job := nil;
  FSubmitLock.Enter;
  try
    if Handler.JobSystem.Jobs.ActiveCount(csWebUISortTextsJobKind) <
      csWebUIMaxActiveSortJobs then
      Job := Handler.JobSystem.SubmitHeld(TWebUISortTextsJob.Create(FCatalogue,
        Handler.JobSystem.CheckpointSlot, Entry, Handler.EngineSettings,
        FStore, Question, Texts, SourceText, IsCareful,
        Handler.Options.TestStepDelayMs));
  finally
    FSubmitLock.Leave;
  end;
  if Job = nil then
  begin
    SendError(AResponse, 429, Format('%d lists are already being sorted or' +
      ' waiting. Wait until one is done, or stop one, then sort again.',
      [csWebUIMaxActiveSortJobs]), 'sort_jobs_busy');
    exit;
  end;
  try
    Snapshot := Handler.JobSystem.Jobs.SnapshotJSON(Job.Id);
  finally
    Job.Release();
  end;
  if Snapshot = nil then
    SendJSONWithTime(AResponse, 200, 'job', TJSONNull.Create())
  else SendJSONWithTime(AResponse, 200, 'job', Snapshot);
end;

end.
