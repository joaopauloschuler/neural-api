unit uwebuisynth;

(*
uwebuisynth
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

// uwebuisynth -- the Synth feature of WebUIServer (no model):
//   POST /api/synth  {"score": TEXT, "bars"?, "seed"?, "check"?}  music from
//                    a JSON score (examples/Synth/SCORE-FORMAT.md; check,
//                    default true: info.check, how it sits under narration), or
//                    {"sound": NAME, "duration"?, "pitch"?, "intensity"?,
//                    "seed"?}  one sound effect -> the job (kind "synth")
//   GET  /api/synth/catalogue        templates, instruments, effects, sounds
//   GET  /api/synth/templates/<name> {"name", "text"}: a template's score
// The HTTP thread reads the score (a refused one: 400 score_problems with
// error.problems [{place, sentence}]); a TWebUISynthJob renders it on the
// compute lane with NeuralDefaultThreadCount threads into a WAV of the output
// store; a score's text is kept beside it as the companion "score".
// The templates are the files of examples/Synth/templates (SynthFindTemplateDir),
// the same the command-line program examples/Synth reads.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fpjson, fphttpserver,
  neuralsynthdsp, neuralsynthscore, neuralsynthrender, uwebuihttp, uwebuijobs,
  uwebuioutputs;

const
  csWebUISynthPath = '/api/synth';
  csWebUISynthCatalogueRoute = '/api/synth/catalogue';
  csWebUISynthTemplatesPrefix = '/api/synth/templates/';
  csWebUISynthKind = 'synth';

type
  // Renders a score (Settings.mode "score") or a sound effect (mode "sound")
  // into a WAV. The score was read on the HTTP thread.
  // Coded by Claude (AI).
  TWebUISynthJob = class(TWebUIOutputJob)
  private
    FIsSound: boolean;
    FScore: TSynthScore;
    FScoreText: string;
    function RenderProgress(const Progress: TSynthRenderProgress): boolean;
  protected
    procedure WriteOutput(const FileName: string; Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
    // Called after a score's WAV is written, with its samples and Render's
    // numbers (Info filled); writes nothing by default.
    procedure ScoreWritten(const Channels: TSynthChannels;
      const Render: TSynthRender; Info: TJSONObject); virtual;
    property Score: TSynthScore read FScore;
  public
    // A score job: Score as read from ScoreText (Settings: mode, title, seed,
    // bars, check); AKind: the output kind.
    constructor CreateForScore(AStore: TWebUIOutputStore; ASettings: TJSONObject;
      const AScore: TSynthScore; const AScoreText: string; AStepDelayMs: integer;
      const AKind: string = csWebUISynthKind);
    // A sound job (Settings: mode, sound, duration, pitch, intensity, seed).
    constructor CreateForSound(AStore: TWebUIOutputStore; ASettings: TJSONObject;
      AStepDelayMs: integer);
  end;

  // The Synth routes. The store is not owned.
  // Coded by Claude (AI).
  TWebUISynthFeature = class(TWebUIOutputFeature)
  private
    procedure HandleCatalogue(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleTemplate(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  protected
    function AcceptRequest(RequestObject: TJSONObject; out Job: TWebUIOutputJob;
      out Status: integer; out ErrorCode, ErrorText: string;
      out Details: TJSONObject): boolean; override;
  public
    constructor Create(AStore: TWebUIOutputStore);
    procedure RegisterRoutes(); override;
  end;

// "text", "an object", ... for a refusal of a value of the wrong JSON type.
function WebUIJSONTypeWords(Node: TJSONData): string;
// Node as JSON text in its key order, numbers as Python writes them (a float
// keeps its ".0"); the same text for any layout of the same JSON.
function ScoreJSONText(Node: TJSONData): string;

implementation

uses
  Math, neuralchathttp, neuralthread, neuralsynththeory,
  neuralsynthsounds, neuralsynthcheck, neuralsynthcatalogue;

{ TWebUISynthJob }

constructor TWebUISynthJob.CreateForScore(AStore: TWebUIOutputStore;
  ASettings: TJSONObject; const AScore: TSynthScore; const AScoreText: string;
  AStepDelayMs: integer; const AKind: string);
var
  ShownTitle: string;
begin
  ShownTitle := AScore.Title;
  if ShownTitle = '' then ShownTitle := 'score';
  inherited Create(AKind, WebUIJobTitle('Synth', ShownTitle), AStore,
    ASettings, 'wav', AStepDelayMs);
  FScore := AScore;
  FScoreText := AScoreText;
  FDoingText := 'making the music';
  FSmallerText := 'Render fewer bars or fewer tracks.';
  AddCompanion('score', 'score.json');
end;

constructor TWebUISynthJob.CreateForSound(AStore: TWebUIOutputStore;
  ASettings: TJSONObject; AStepDelayMs: integer);
begin
  inherited Create(csWebUISynthKind, WebUIJobTitle('Sound',
    ASettings.Get('sound', '')), AStore, ASettings, 'wav', AStepDelayMs);
  FIsSound := true;
  FDoingText := 'making the sound';
  FSmallerText := 'Choose a shorter duration.';
end;

function TWebUISynthJob.RenderProgress(
  const Progress: TSynthRenderProgress): boolean;
var
  Detail: string;
begin
  if Progress.IsChecking then
  begin
    // The render is done; the check measures it (Stop still ends it).
    ReportProgress(1, Progress.TrackCount, Progress.TrackCount, 'Checking the piece');
    Result := not CancelRequested;
    Exit;
  end;
  if Progress.TrackPos < Progress.TrackCount then
    Detail := Format('Track %d of %d: %s', [Progress.TrackPos + 1,
      Progress.TrackCount, Progress.TrackName])
  else Detail := 'Finishing the piece';
  ReportProgress(Progress.Fraction, Progress.TrackPos, Progress.TrackCount,
    Detail);
  if StepDelayMs > 0 then Sleep(StepDelayMs);
  Result := not CancelRequested;
end;

procedure TWebUISynthJob.WriteOutput(const FileName: string; Info: TJSONObject);
var
  Fft: TSynthFFT;
  Channels: TSynthChannels;
  Options: TSynthRenderOptions;
  Render: TSynthRender;
  Warnings: TJSONArray;
  SamplePos, WarningPos: integer;
  Peak: double;
  ScoreFile: TStringStream;
  Report: TSynthCheckReport;
  Checked: TJSONObject;
begin
  if FIsSound then
  begin
    ReportStep(-1, 0, 0, 'Making the sound');
    Fft := Default(TSynthFFT);
    try
      Channels := SynthRenderSound(Fft, Settings.Get('sound', ''),
        Settings.Get('duration', 0.0), Settings.Get('pitch', 0.0),
        Settings.Get('intensity', 0.0), Settings.Get('seed', int64(1)));
    finally
      SynthFFTRelease(Fft);
    end;
    CheckCancelled();
    Peak := 0;
    for SamplePos := 0 to High(Channels[0]) do
      Peak := Max(Peak, Abs(Channels[0][SamplePos]));
  end
  else
  begin
    Options := SynthDefaultRenderOptions;
    Options.ThreadCount := NeuralDefaultThreadCount;
    if Settings.Find('bars') <> nil then
    begin
      Options.Bars := SynthParseBarRange(Settings.Strings['bars'], FScore);
      Options.HasBars := true;
    end;
    Options.OnProgress := @RenderProgress;
    Checked := nil;
    try
      // The check measures the same render (one render, then a few seconds of measuring).
      if Settings.Get('check', true) then
      begin
        Report := SynthCheckScore(FScore, Options, Render);
        Checked := SynthCheckJSON(Report);
        Checked.Add('text', SynthCheckText(Report));
      end
      else Render := SynthRenderScore(FScore, Options);
    except
      Checked.Free;
      raise;
    end;
    // Info owns it from here.
    if Checked <> nil then Info.Add('check', Checked);
    Channels := Render.Channels;
    Peak := Render.Peak;
    Info.Add('loudness_lufs', SynthNumberJSON(RoundTo(Render.Loudness, -2)));
    Warnings := TJSONArray.Create;
    for WarningPos := 0 to High(Render.Warnings) do
      Warnings.Add(Render.Warnings[WarningPos]);
    Info.Add('warnings', Warnings);
    ScoreFile := TStringStream.Create(FScoreText);
    try
      ScoreFile.SaveToFile(CompanionTempName('score.json'));
    finally
      ScoreFile.Free;
    end;
  end;
  ReportProgress(1, 0, 0, 'Writing the WAV');
  SynthWriteWav(FileName, Channels);
  Info.Add('duration_seconds', SynthNumberJSON(RoundTo(Length(Channels[0]) /
    csSynthRate, -3)));
  Info.Add('sample_rate', csSynthRate);
  Info.Add('channels', Length(Channels));
  if Peak > 0 then
    Info.Add('peak_dbfs', SynthNumberJSON(RoundTo(20 * Log10(Peak), -2)))
  else Info.Add('peak_dbfs', TJSONNull.Create());
  if not FIsSound then ScoreWritten(Channels, Render, Info);
end;

procedure TWebUISynthJob.ScoreWritten(const Channels: TSynthChannels;
  const Render: TSynthRender; Info: TJSONObject);
begin
end;

function TWebUISynthJob.GenerateFailureText(const Reason: string): string;
begin
  if FIsSound then
    Result := 'The sound was not made (' + Reason + ').'
  else
    Result := 'The music was not made (' + Reason + '). Change the score and' +
      ' press Render again.';
end;

{ TWebUISynthFeature }

constructor TWebUISynthFeature.Create(AStore: TWebUIOutputStore);
begin
  inherited Create(AStore, csWebUISynthPath);
end;

procedure TWebUISynthFeature.RegisterRoutes();
begin
  inherited RegisterRoutes();
  Handler.AddRoute('GET', csWebUISynthCatalogueRoute, @HandleCatalogue);
  Handler.AddRoute('GET', csWebUISynthTemplatesPrefix, @HandleTemplate);
end;

function WebUIJSONTypeWords(Node: TJSONData): string;
begin
  case Node.JSONType of
    jtString: Result := 'text';
    jtBoolean: Result := 'true or false';
    jtArray: Result := 'a list';
    jtObject: Result := 'an object';
    jtNumber: Result := 'a number';
  else
    Result := 'null';
  end;
end;

// The number Name of a request into Value (absent or null: Value stays); a
// number from Low to High, whole when IsWhole; false with the refusal.
function ReadSynthNumber(RequestObject: TJSONObject; const Name, Words: string;
  Low, High: double; IsWhole: boolean; var Value: double; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  Node: TJSONData;
  Number: double;
  Kind: string;
begin
  Node := FindRequestValue(RequestObject, Name);
  if Node = nil then Exit(true);
  if IsWhole then Kind := 'a whole number' else Kind := 'a number';
  Kind := Format('%s must be %s from %s to %s', [Words, Kind,
    SynthNumberText(Low), SynthNumberText(High)]);
  if Node.JSONType <> jtNumber then
    Exit(WebUIRefuse(400, Name + '_invalid', Kind + ', not ' +
      WebUIJSONTypeWords(Node) + '.', Status, ErrorCode, ErrorText));
  Number := Node.AsFloat;
  if IsNan(Number) or IsInfinite(Number) or (Number < Low) or
    (Number > High) or (IsWhole and (Frac(Number) <> 0)) then
    Exit(WebUIRefuse(400, Name + '_out_of_range', Kind + '; got ' +
      SynthNumberText(Number) + '.', Status, ErrorCode, ErrorText));
  Value := Number;
  Result := true;
end;

// fpjson's AsJSON would give 3.0000000000000000E-001 for 0.3.
function ScoreJSONText(Node: TJSONData): string;
var
  ItemPos: integer;
begin
  case Node.JSONType of
    jtObject:
      begin
        Result := '{';
        for ItemPos := 0 to Node.Count - 1 do
        begin
          if ItemPos > 0 then Result := Result + ', ';
          Result := Result + '"' + StringToJSONString(
            TJSONObject(Node).Names[ItemPos]) + '": ' +
            ScoreJSONText(Node.Items[ItemPos]);
        end;
        Result := Result + '}';
      end;
    jtArray:
      begin
        Result := '[';
        for ItemPos := 0 to Node.Count - 1 do
        begin
          if ItemPos > 0 then Result := Result + ', ';
          Result := Result + ScoreJSONText(Node.Items[ItemPos]);
        end;
        Result := Result + ']';
      end;
    jtNumber:
      if TJSONNumber(Node).NumberType = ntFloat then
        Result := SynthNumberText(Node.AsFloat, true)
      else
        Result := Node.AsJSON;
  else
    Result := Node.AsJSON;
  end;
end;

// The refusal of a score with Problems [{place, sentence}] (owned by Details).
function RefuseScore(Problems: TJSONArray; const Text: string;
  out Details: TJSONObject; out Status: integer; out ErrorCode,
  ErrorText: string): boolean;
begin
  Details := TJSONObject.Create(['problems', Problems]);
  Result := WebUIRefuse(400, 'score_problems', Text, Status, ErrorCode,
    ErrorText);
end;

function TWebUISynthFeature.AcceptRequest(RequestObject: TJSONObject;
  out Job: TWebUIOutputJob; out Status: integer; out ErrorCode,
  ErrorText: string; out Details: TJSONObject): boolean;
var
  Node, ScoreNode: TJSONData;
  Settings: TJSONObject;
  Score: TSynthScore;
  ScoreText, Name, Place, Sentence, Problem: string;
  Bars: TSynthBarRange;
  Sound: TSynthSound;
  Duration, Pitch, Intensity, SeedValue, BarValue: double;
  CheckNode: TJSONData;
begin
  Job := nil;
  Details := nil;
  Node := FindRequestValue(RequestObject, 'sound');
  ScoreNode := FindRequestValue(RequestObject, 'score');
  if (Node <> nil) and (ScoreNode <> nil) then
    Exit(WebUIRefuse(400, 'score_and_sound', 'Send a score or a sound, not' +
      ' both.', Status, ErrorCode, ErrorText));
  if Node <> nil then
  begin
    if FindRequestValue(RequestObject, 'bars') <> nil then
      Exit(WebUIRefuse(400, 'bars_with_sound', 'Bars belong to a score; a' +
        ' sound effect has none.', Status, ErrorCode, ErrorText));
    if FindRequestValue(RequestObject, 'check') <> nil then
      Exit(WebUIRefuse(400, 'check_with_sound', 'The check is for music; a' +
        ' sound effect has none.', Status, ErrorCode, ErrorText));
    if Node.JSONType <> jtString then
      Exit(WebUIRefuse(400, 'sound_invalid', 'The sound must be a sound''s' +
        ' name as text, not ' + WebUIJSONTypeWords(Node) + '.', Status,
        ErrorCode, ErrorText));
    Name := Node.AsString;
    if SynthSoundIndex(Name) < 0 then
      Exit(WebUIRefuse(400, 'sound_unknown', UpCase(Copy(
        SynthUnknownSoundMessage(Name), 1, 1)) + Copy(
        SynthUnknownSoundMessage(Name), 2, MaxInt) + '.', Status, ErrorCode,
        ErrorText));
    Sound := SynthSoundNamed(Name);
    Duration := Sound.Duration;
    Pitch := csSynthSoundPitchDefault;
    Intensity := csSynthSoundIntensityDefault;
    SeedValue := csSynthSoundSeedDefault;
    if not ReadSynthNumber(RequestObject, 'duration', 'The duration of ' +
      Name + ' (seconds)', Sound.DurationLow, Sound.DurationHigh, false,
      Duration, Status, ErrorCode, ErrorText) then Exit(false);
    if not ReadSynthNumber(RequestObject, 'pitch', 'The pitch (semitones)',
      csSynthSoundPitchLow, csSynthSoundPitchHigh, false, Pitch, Status,
      ErrorCode, ErrorText) then Exit(false);
    if not ReadSynthNumber(RequestObject, 'intensity', 'The intensity',
      csSynthSoundIntensityLow, csSynthSoundIntensityHigh, false, Intensity,
      Status, ErrorCode, ErrorText) then Exit(false);
    if not ReadSynthNumber(RequestObject, 'seed', 'The seed', 0,
      csSynthSoundSeedHigh, true, SeedValue, Status, ErrorCode, ErrorText) then
      Exit(false);
    // The checks of neuralsynthsounds still hold the last word.
    if SynthSoundProblem(Name, Duration, Pitch, Intensity, Trunc(SeedValue),
      Place, Sentence) then
      Exit(WebUIRefuse(400, Place + '_out_of_range', UpCase(Sentence[1]) +
        Copy(Sentence, 2, MaxInt) + '.', Status, ErrorCode, ErrorText));
    Settings := TJSONObject.Create(['mode', 'sound', 'sound', Name]);
    Settings.Add('duration', SynthNumberJSON(Duration));
    Settings.Add('pitch', SynthNumberJSON(Pitch));
    Settings.Add('intensity', SynthNumberJSON(Intensity));
    Settings.Add('seed', Trunc(SeedValue));
    Job := TWebUISynthJob.CreateForSound(FStore, Settings,
      Handler.Options.TestStepDelayMs);
    Exit(true);
  end;
  if ScoreNode = nil then
    Exit(WebUIRefuse(400, 'score_missing', 'Write a score or pick a' +
      ' template, or choose a sound effect.', Status, ErrorCode, ErrorText));
  // The score's JSON text, or the score itself as an object (written out
  // as JSON text for the reader and for score_url).
  if ScoreNode.JSONType = jtObject then ScoreText := ScoreJSONText(ScoreNode)
  else if ScoreNode.JSONType = jtString then ScoreText := ScoreNode.AsString
  else
    Exit(WebUIRefuse(400, 'score_invalid', 'The score must be the score''s' +
      ' JSON text in a string, or the score as a JSON object, not ' +
      WebUIJSONTypeWords(ScoreNode) + '.', Status, ErrorCode, ErrorText));
  if Trim(ScoreText) = '' then
    Exit(WebUIRefuse(400, 'score_missing', 'Write a score or pick a' +
      ' template, or choose a sound effect.', Status, ErrorCode, ErrorText));
  try
    Score := SynthReadScore(ScoreText, 'score');
  except
    on E: ESynthScoreProblems do
      Exit(RefuseScore(SynthProblemsJSON(E), Format('The score has %d' +
        ' problem(s); fix them and press Render again.',
        [Length(E.Problems)]), Details, Status, ErrorCode, ErrorText));
  end;
  Problem := SynthRenderLimitProblem(Score);
  if Problem <> '' then
    Exit(RefuseScore(TJSONArray.Create([SynthProblemJSON('score', Problem)]),
      'The score is too long to render.', Details, Status, ErrorCode,
      ErrorText));
  SeedValue := Score.Seed;
  if not ReadSynthNumber(RequestObject, 'seed', 'The seed', 0,
    csSynthSoundSeedHigh, true, SeedValue, Status, ErrorCode, ErrorText) then
    Exit(false);
  Score.Seed := Trunc(SeedValue);
  Node := FindRequestValue(RequestObject, 'bars');
  if Node <> nil then
  begin
    if Node.JSONType = jtNumber then
    begin
      BarValue := 0;
      if not ReadSynthNumber(RequestObject, 'bars', 'A bar number', 1,
        SynthScoreBars(Score), true, BarValue, Status, ErrorCode, ErrorText) then
        Exit(false);
      Sentence := IntToStr(Trunc(BarValue));
    end
    else if Node.JSONType = jtString then Sentence := Trim(Node.AsString)
    else
      Exit(WebUIRefuse(400, 'bars_invalid', 'The bars must be text such as' +
        ' "9-16", "9" or a section''s name, or a bar number, not ' +
        WebUIJSONTypeWords(Node) + '.', Status, ErrorCode, ErrorText));
    try
      Bars := SynthParseBarRange(Sentence, Score);
    except
      on E: ESynthRenderRefused do
        Exit(RefuseScore(TJSONArray.Create([SynthProblemJSON('bars',
          E.Message)]), 'The bars to render are not in the score.', Details,
          Status, ErrorCode, ErrorText));
    end;
  end;
  CheckNode := FindRequestValue(RequestObject, 'check');
  if (CheckNode <> nil) and (CheckNode.JSONType <> jtBoolean) then
    Exit(WebUIRefuse(400, 'check_invalid', 'The check must be true or false,' +
      ' not ' + WebUIJSONTypeWords(CheckNode) + '.', Status, ErrorCode,
      ErrorText));
  Settings := TJSONObject.Create(['mode', 'score', 'title', Score.Title,
    'seed', Score.Seed]);
  Settings.Add('check', (CheckNode = nil) or CheckNode.AsBoolean);
  if Node <> nil then
    Settings.Add('bars', IntToStr(Bars.FirstBar + 1) + '-' +
      IntToStr(Bars.EndBar));
  Job := TWebUISynthJob.CreateForScore(FStore, Settings, Score, ScoreText,
    Handler.Options.TestStepDelayMs);
  Result := true;
end;

procedure TWebUISynthFeature.HandleCatalogue(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  Reply: TJSONObject;
  TemplateDir: string;
begin
  TemplateDir := SynthFindTemplateDir;
  Reply := TJSONObject.Create();
  try
    Reply.Add('templates', SynthTemplatesJSON(TemplateDir));
    // No template folder: the sentence says where the server looked.
    if TemplateDir = '' then
      Reply.Add('templates_problem', UpCase(SynthTemplateDirMissingText[1]) +
        Copy(SynthTemplateDirMissingText, 2, MaxInt) + '.');
    Reply.Add('instruments', SynthInstrumentsJSON);
    Reply.Add('effects', SynthEffectsJSON);
    Reply.Add('sounds', SynthSoundsJSON);
  except
    Reply.Free;
    raise;
  end;
  SendJSON(AResponse, 200, Reply);
end;

procedure TWebUISynthFeature.HandleTemplate(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  Text: string;
begin
  try
    Text := SynthTemplateText(SynthFindTemplateDir, PathRest);
  except
    on E: ESynthTemplateRefused do
    begin
      SendError(AResponse, 404, UpCase(E.Message[1]) + Copy(E.Message, 2,
        MaxInt) + '.', 'template_not_found');
      exit;
    end;
  end;
  SendJSON(AResponse, 200, TJSONObject.Create(['name', PathRest, 'text',
    Text]));
end;

end.
