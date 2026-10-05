import { useRef, useState } from "react";

export default function Dropzone({ label, file, onFile, multiple = false }) {
  const input = useRef();
  const [over, setOver] = useState(false);
  const preview = file && !multiple ? URL.createObjectURL(file) : null;

  const pick = (files) => {
    if (!files || !files.length) return;
    onFile(multiple ? files : files[0]);
  };

  return (
    <div
      className={`dropzone ${over ? "over" : ""}`}
      onClick={() => input.current.click()}
      onDragOver={(e) => { e.preventDefault(); setOver(true); }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => { e.preventDefault(); setOver(false); pick(e.dataTransfer.files); }}
    >
      <input ref={input} type="file" accept="image/*" multiple={multiple} hidden
             onChange={(e) => pick(e.target.files)} />
      {preview ? (
        <img src={preview} alt={label} />
      ) : (
        <div className="dz-empty">
          <div className="dz-icon">⬆</div>
          <strong>{label}</strong>
          <span>Drag &amp; drop or click · JPG / PNG</span>
        </div>
      )}
      {file && <div className="dz-name">{multiple ? `${file.length} file(s) selected` : file.name}</div>}
    </div>
  );
}