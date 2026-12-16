from pathlib import Path
import shutil
base=Path("crates/polars-parquet/src/parquet/encoding/bitpacked")
dst=Path(__file__).parent/"bitpacked"
dst.mkdir(exist_ok=True)
for name in ("encode.rs","pack.rs","unpack.rs"):
    shutil.copyfile(base/name,dst/name)
(dst/"mod.rs").write_text((base/"mod.rs").read_text().replace("mod decode;","").replace("pub use decode::{ChunkedDecoder, Decoder};",""))
