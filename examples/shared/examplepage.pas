unit examplepage;
(*
examplepage: puts an example's page together as one HTML file that needs no other file. README.md shows how to use it.

examplepage.js and examplepage.css are the shared script and styles. They are inside the program as the resource
examplepage.res. After a change to one of them, run this in this folder and build the examples again (lazbuild -B or fpc -B):
  fpcres -of res -o examplepage.res examplepage.rc

Coded by Claude (AI). GPL v2 or later, like neural-api.
*)
{$mode objfpc}{$H+}

interface

// Adds Item to the comma separated List, the inside of a JSON list.
procedure AddItem(var List: string; const Item: string);
// A number with a decimal point, whatever the locale.
function JsonNumber(Value: double; Decimals: integer): string;
// Text (UTF-8) in quotes, safe inside the script of a page.
function JsonText(const Text: string): string;
// Bytes as base64 text in quotes. examplePage.bytes turns it into a Uint8Array.
function JsonBytes(const Bytes: string): string;
// The exact values as base64 text in quotes. examplePage.singles turns it into a Float32Array.
function JsonSingles(const Values: array of single): string;

// A page that calls ScriptName.show(document.body, Data). Data is JSON.
// The script and its styles are the resources <ScriptName>_JS and <ScriptName>_CSS of the program.
// ExtraScript names one more script resource, such as 'exampleNet'.
function PageText(const Title, ScriptName, Data: string; const ExtraScript: string = ''): string;
// Prints a text in lines of at most 90 characters, each with Indent before it.
procedure Say(const Indent, Text: string);
// Writes the page and prints where it is. If that fails it prints the reason and sets ExitCode to 1.
procedure SavePage(const FileName, Page: string);

implementation

{$R examplepage.res}

uses {$IFDEF WINDOWS} Windows, {$ENDIF} Classes, SysUtils, fpjson, base64;   // Windows has RT_RCDATA

procedure AddItem(var List: string; const Item: string);
begin
  if List <> '' then List := List + ',';
  List := List + Item;
end;

function JsonNumber(Value: double; Decimals: integer): string;
begin
  Str(Value:0:Decimals, Result);
end;

// The code page labels keep Free Pascal from converting the UTF-8 bytes where the system code page is another one.
function JsonText(const Text: string): string;
var Escaped: RawByteString;
begin
  Escaped := Text;
  SetCodePage(Escaped, CP_UTF8, False);
  Escaped := StringToJSONString(Escaped);
  SetCodePage(Escaped, DefaultSystemCodePage, False);
  Result := '"' + StringReplace(Escaped, '<', '\u003c', [rfReplaceAll]) + '"';
end;

function JsonBytes(const Bytes: string): string;
begin
  Result := '"' + EncodeStringBase64(Bytes) + '"';
end;

function JsonSingles(const Values: array of single): string;
var Bytes: string;
begin
  SetLength(Bytes, Length(Values) * SizeOf(single));
  if Bytes <> '' then Move(Values[0], Bytes[1], Length(Bytes));
  Result := JsonBytes(Bytes);
end;

function ResourceText(const Name: string): string;
var Stream: TResourceStream;
begin
  Stream := TResourceStream.Create(HInstance, UpperCase(Name), RT_RCDATA);
  SetLength(Result, Stream.Size);
  Stream.ReadBuffer(Result[1], Stream.Size);
  Stream.Free;
end;

function PageText(const Title, ScriptName, Data: string; const ExtraScript: string = ''): string;
var Scripts: string;
begin
  Scripts := ResourceText('examplepage_js');
  if ExtraScript <> '' then Scripts := Scripts + ResourceText(ExtraScript + '_js');
  Result := '<!doctype html>' + LineEnding +
    '<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">' + LineEnding +
    '<title>' + Title + '</title>' + LineEnding +
    '<style>' + LineEnding + ResourceText('examplepage_css') + ResourceText(ScriptName + '_css') + '</style></head>' + LineEnding +
    '<body><script>' + LineEnding + Scripts + ResourceText(ScriptName + '_js') +
    ScriptName + '.show(document.body, ' + Data + ');' + LineEnding + '</script></body></html>' + LineEnding;
end;

// WrapText of SysUtils breaks a line only after the limit, and never between two quotation marks.
procedure Say(const Indent, Text: string);
const LINE_WIDTH = 90;
var Line, NextWord, Rest: string; Cut: integer;
begin
  Line := Indent;
  Rest := Text + ' ';
  while Rest <> '' do
  begin
    Cut := Pos(' ', Rest);
    NextWord := Copy(Rest, 1, Cut - 1);
    Delete(Rest, 1, Cut);
    if (Line <> Indent) and (Length(Line) + 1 + Length(NextWord) > LINE_WIDTH) then begin WriteLn(Line); Line := Indent; end;
    if Line <> Indent then Line := Line + ' ';
    Line := Line + NextWord;
  end;
  WriteLn(Line);
end;

procedure SavePage(const FileName, Page: string);
var PageFile: Text;
begin
  try
    AssignFile(PageFile, FileName); Rewrite(PageFile);
    Write(PageFile, Page);
    CloseFile(PageFile);
    WriteLn('Open this page in a browser: ', ExpandFileName(FileName));
  except
    on E: Exception do
    begin
      WriteLn(StdErr, ApplicationName, ': cannot write ', FileName, ': ', E.Message);
      ExitCode := 1;
    end;
  end;
end;

end.
