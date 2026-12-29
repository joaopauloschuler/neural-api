unit examplepicture;
(*
examplepicture: puts a picture into the data of a page. examplePage.picture turns it into an address for an <img> or an SVG <image>.

Coded by Claude (AI). GPL v2 or later, like neural-api.
*)
{$mode objfpc}{$H+}

interface
uses FPImage;

// The picture as PNG, 8 bits for each colour, as base64 text in quotes. HasAlpha keeps its transparency.
function JsonPicture(Image: TFPCustomImage; HasAlpha: boolean = False): string;

implementation

uses Classes, FPWritePNG, examplepage;

// The rows stay unfiltered, the default of TFPWriterPNG: with one of its filters it writes a wrong picture.
function JsonPicture(Image: TFPCustomImage; HasAlpha: boolean = False): string;
var Writer: TFPWriterPNG; Stream: TStringStream;
begin
  Writer := TFPWriterPNG.Create(); Stream := TStringStream.Create('');
  Writer.Indexed := False; Writer.WordSized := False; Writer.UseAlpha := HasAlpha;
  Image.SaveToStream(Stream, Writer);
  Result := JsonBytes(Stream.DataString);
  Stream.Free; Writer.Free;
end;

end.
