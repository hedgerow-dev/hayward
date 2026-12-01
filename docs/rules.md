# Rule catalogue

Every rule Hayward can emit, with its severity, CWE mapping and trigger
condition. Rule identifiers are stable: they are what you put in a
suppression, a ticket or a dashboard, so they do not get renamed.

Hayward dispatches on magic bytes, walks the container, and simulates the
pickle virtual machine without importing or executing anything it reads.

Some tools write tensors to disk under the names the file gives them, so
Hayward checks tensor names as filesystem paths. A traversal segment or an
embedded newline in a tensor name is not something a training run produces.

Severity is fixed per rule except `MFV-PICKLE-005` and `MFV-PICKLE-006`, which
derive theirs from the strength of the evidence found.

## Pickle and pickle-bearing formats

| Rule | Severity | CWE | Fires when |
|------|----------|-----|------------|
| `MFV-PICKLE-001` | CRITICAL | 502 | References a callable that grants code or command execution on load |
| `MFV-PICKLE-002` | HIGH | 502 | Stream will not parse as opcodes but carries suspicious byte patterns |
| `MFV-PICKLE-003` | HIGH | - | Compressed member exceeds the decompressed-size limit, possible zip bomb (a stored one past the limit has its start scanned and the rest reported as `MFV-SKIP-002`). Also a compressed tar member that would decompress to over 100 times the file size, or a tar long-name or pax header over 1 MB: both stop the walk, so they are reported HIGH rather than only as a coverage gap |
| `MFV-PICKLE-004` | INFO | 502 | References a global on neither the allow nor the deny list |
| `MFV-PICKLE-005` | CRITICAL/HIGH/MEDIUM/LOW | 502 | An unknown callable's **resolved arguments** convict it: a URL, a shell-shaped string, a `(host, port)` pair, or a literal naming a denied global. Severity follows the strength of the signal, never the callable's name. CRITICAL only when a module importer (`importlib.import_module`) is handed a denied module such as `os`: the first step of a gadget chain |
| `MFV-PICKLE-006` | HIGH/MEDIUM | 502 | An allow-listed callable is handed an argument no legitimate model would supply |
| `MFV-PICKLE-007` | HIGH | 502 | Memo slots sit in a band far from the rest of the stream, the signature of a spliced-in pickle |
| `MFV-PICKLE-008` | CRITICAL | 502 | A **second pickle stream is carried as a bytes literal** and references a denied callable. `numpy.load(BytesIO(<pickle>))` is the shape: the outer callable is on no deny list and the payload exists only once the inner bytes are read |
| `MFV-JOBLIB-002` | HIGH | - | joblib's compressed payload exceeds the decompressed-size limit |

## SafeTensors

| Rule | Severity | CWE | Fires when |
|------|----------|-----|------------|
| `MFV-ST-001` | HIGH | - | File is under 8 bytes |
| `MFV-ST-002` | HIGH | - | Declared header size exceeds the limit |
| `MFV-ST-003` | HIGH | - | Header extends past the end of the file |
| `MFV-ST-004` | HIGH | - | Header is not valid JSON |
| `MFV-ST-005` | CRITICAL | - | Metadata carries keys that could attempt execution on load |
| `MFV-ST-006` | HIGH | 787 | Offsets, shapes and dtypes do not agree with the file (loaders allocate and `memcpy` from these numbers), **or a tensor name carries a path**: traversal segment, absolute or drive-absolute path, embedded NUL or newline |

## GGUF

| Rule | Severity | CWE | Fires when |
|------|----------|-----|------------|
| `MFV-GGUF-001` | INFO | - | Magic number missing or invalid, and the bytes are not a format Hayward recognises as dangerous. **Not a clean verdict**, see coverage limits. A pickle or zip wearing a `.gguf` name is `MFV-CONFUSE-001` at HIGH |
| `MFV-GGUF-002` | CRITICAL | - | Metadata carries suspicious content |
| `MFV-GGUF-003` | CRITICAL | 94, 1336 | `tokenizer.chat_template` contains a code-execution construct in Jinja2 syntax |
| `MFV-GGUF-004` | INFO | - | Magic is valid but the KV section will not parse. **Not a clean verdict**, see coverage limits |
| `MFV-GGUF-005` | HIGH | 787, 190 | Container arithmetic wraps or overruns the file (the `CVE-2025-53630` / `CVE-2026-27940` / `CVE-2026-33298` class), **or a tensor name carries a path** |
| `MFV-GGUF-006` | HIGH | 1427, 77 | A `tokenizer.chat_template*` writes a shell command into the conversation (the `MFV-HF-005` check in GGUF) |

## HuggingFace / transformers JSON config

transformers loads these files straight from a model repo, so a malicious
value executes on load. `MFV-HF-001` is the `MFV-GGUF-003` chat_template
threat carried in the standalone JSON files (`tokenizer_config.json`,
`chat_template.json`) instead of GGUF metadata, matched the same way: only a
code-execution construct in Jinja **code position** fires it, never ordinary
`{{ }}` substitution. `MFV-HF-002` is the HuggingFace-hub remote-code vector:
`auto_map` names custom Python modules the loader imports and executes, and a
config that ships `trust_remote_code: true` asserts its own code should be
trusted. Both are surfaces, not proof of malice, so they are HIGH, not
CRITICAL.

| Rule | Severity | CWE | Fires when |
|------|----------|-----|------------|
| `MFV-HF-001` | CRITICAL | 94, 1336 | A `.json` config's `chat_template`, or a standalone `.jinja` chat template, contains a code-execution construct in Jinja2 code position (the `MFV-GGUF-003` threat in JSON) |
| `MFV-HF-002` | HIGH | 94 | A `.json` config declares `auto_map` (custom modules the loader imports and runs) or ships `trust_remote_code: true` |
| `MFV-HF-005` | HIGH | 1427, 77 | A chat template's rendered text (prose, and string literals inside Jinja blocks) carries a shell command: a download tool fetching a URL, output piped into a shell, a PowerShell download, or a reverse shell. Nothing runs on load, but the text lands in every conversation, so an agent that runs the model's tool calls can be told to run it |

## Other formats

| Rule | Severity | CWE | Fires when |
|------|----------|-----|------------|
| `MFV-TORCH-001` | LOW | - | Python source in a torch.package layout is present. A trust-boundary signal, not proof of a malicious operation. Members must match a container marker at the same archive root |
| `MFV-TORCH-003` | INFO | - | TorchScript graph source is present. The JIT parses it; what its operators do is not assessed. **Not a clean verdict**, see coverage limits |
| `MFV-TORCH-002` | HIGH | 94 | Packaged Python contains a statically resolved explicit execution call (`eval`, `exec`, OS shell, or subprocess). Reports source member and operation line; import/invocation reachability and intent remain unverified |
| `MFV-KERAS-001` | HIGH | 502 | Lambda layer embedding a marshalled Python function |
| `MFV-KERAS-002` | INFO | 502 | Layer class not on the known-builtin list |
| `MFV-ONNX-001` | HIGH | 502, 94 | Custom op with documented code-execution behaviour (PyOp/PythonOp) |
| `MFV-ONNX-002` | MEDIUM | 22 | An `external_data` location with `..` traversal or an absolute path. Any other path-shaped `..` string (a training path in metadata) is reported at INFO |
| `MFV-ONNX-003` | HIGH | 502 | `external_data` key beyond the four the format defines. `CVE-2026-34445` |
| `MFV-ONNX-004` | HIGH | 918 | `external_data` location points off the filesystem (a URL, UNC or protocol-relative reference). The loader fetches what `location` names, so loading the model issues a request. A published proof of concept points one at `169.254.169.254`, the cloud metadata endpoint |
| `MFV-TF-001` | HIGH | 502, 94 | SavedModel graph op that touches the filesystem or invokes embedded Python |
| `MFV-TFLITE-001` | HIGH | 190, 125 | Tensor dimensions inconsistent with a 32-bit loader. `CVE-2026-42627` |
| `MFV-NPZ-001` | MEDIUM | 22 | NPZ member violates zip-safety discipline (traversal, absolute path, duplicate name) |
| `MFV-ARCHIVE-001` | MEDIUM | 22 | A zip/tar/mar member name is unsafe as an extraction path (a `..` segment, an absolute path, a Windows drive path, a UNC path, or an embedded NUL/newline). Covers the torch zip (`.pt`), the nested zip inside a `.mar`, and the tar-based `.nemo`; `.npz` has its own MFV-NPZ-001. A loader that extracts members to disk writes outside the target directory (zip slip) |
| `MFV-ARCHIVE-002` | MEDIUM | 22, 59 | An archive member is a symlink or hard link whose target escapes the extraction directory (a `..` segment, an absolute path, a Windows drive path, a UNC path, or an embedded NUL/newline). Distinct from MFV-ARCHIVE-001: here the member *is* the link. On extraction the loader creates the link, then a later member written through it lands outside the target directory (the classic tar/zip symlink attack). Covers the tar-based `.nemo` (tar sym/hard links) and the zip containers `.pt`/`.mar` (a member with the `S_IFLNK` unix mode in its external attributes, its body the link target); a link to a safe in-tree target such as `weights/shard1` does not fire. MEDIUM matches MFV-ARCHIVE-001: Hayward never extracts, so the sink is a downstream unpacker |
| `MFV-PMML-001` | HIGH | 611, 918 | External entity declaration. XXE needs no code execution to read files or reach the network |
| `MFV-PMML-002` | HIGH | 94 | Function name associated with code execution in `<Apply>` |
| `MFV-SKOPS-001` | CRITICAL | 502 | skops schema references an execution-granting type |
| `MFV-SKOPS-002` | CRITICAL | 502 | skops loader state contradicts the loader's own contract |
| `MFV-SKOPS-003` | INFO | 502 | skops schema carries something unverifiable from the schema alone |
| `MFV-SKOPS-004` | LOW | 502 | skops archive embeds a pickle stream, defeating the format's premise |
| `MFV-SKOPS-005` | INFO | - | `.skops` extension with no `schema.json` |

## Structural and coverage rules

| Rule | Severity | CWE | Fires when |
|------|----------|-----|------------|
| `MFV-EXEC-001` | HIGH | 506 | A loadable binary (PE, ELF, Mach-O) is embedded. No serialisation format writes one |
| `MFV-CONFUSE-001` | HIGH | - | Extension implies one format, magic bytes say another |
| `MFV-SKIP-001` | LOW | - | File exceeds the 500MB cap and cannot be streamed (ZIP, Keras HDF5 and SafeTensors can) |
| `MFV-SKIP-002` | LOW | - | A tar walk ended early, so members past the failure were never analysed. Includes a compressed tar that would decompress more than 500 MB, and a long-name or pax header over 1 MB. Also a member of a tar, zip or `.npz` past the 200 MB member limit: a pickle or object `.npy` has its start analysed, a nested zip none of it, unless the outer layer is uncompressed (a plain tar, a stored zip member), where it is read in place. Also a zip checkpoint whose members decompress past the 2 GB per-file read budget (`file_read_budget`) |
| `MFV-SKIP-003` | LOW | - | Content could not be verified |
| `MFV-7Z-001` | INFO | - | A `.7z` archive is present and no extractor is available |
| `MFV-LFS-001` | INFO | - | The file is a Git LFS pointer: a placeholder for content stored elsewhere, so the real bytes were never fetched and nothing was scanned |

## Weight values (opt-in)

Emitted only under `--check-weight-values`, which reads every BF16 and F32 tensor of
a SafeTensors file whose layout passed `MFV-ST-006`.

| Rule | Severity | CWE | Fires when |
|------|----------|-----|------------|
| `MFV-ST-007` | HIGH | - | A BF16 or F32 weight is at or above 2^100 (about 1.3e30) and finite: the amplifier of a Weight2Shell-style hardware-dependent backdoor. No weight in 91 real Hub models came near it (largest 1e9). BF16 subnormal counts are reported as detail only |

## Provenance (opt-in)

Emitted only under `--check-signatures`. Detection and structural reporting
only: scanning does no network I/O and no cryptographic verification, so a
present signature is reported, never trusted. Presence is not proof of
authenticity.

| Rule | Severity | CWE | Fires when |
|------|----------|-----|------------|
| `MFV-SIG-001` | INFO | - | A sibling signature or attestation artifact is present (a detached `.sig`, a Sigstore bundle, or an in-toto/SLSA/DSSE attestation). Reported with what it structurally claims, and explicitly **not verified** |

## Coverage limits, stated plainly

**`MFV-SKIP-001/002/003`, `MFV-7Z-001`, `MFV-GGUF-001`, `MFV-GGUF-004`, `MFV-LFS-001`
and `MFV-TORCH-003` are not clean verdicts.** Each means some or all of the file was never analysed.
Treat them as "unknown", never as "safe", and do not count them as detections
when scoring.

Known blind spots as of 2026-08-05:

- **Files over 500MB are read only when the format allows it without loading
  the whole file.** ZIP containers are streamed member by member, and HDF5 is
  streamed to its `model_config` attribute, so oversized `.pt` and Keras `.h5`
  models are both scanned. An oversized SafeTensors file is checked by its
  header (everything a loader acts on); its tensor bytes are not searched for
  embedded binaries. Any other format over the cap reports
  `MFV-SKIP-001` and is not read.
- **`.7z` archives need a system `7zz` or `7z` on PATH.** py7zr is LGPL-2.1 and
  cannot be bundled. With an extractor present the archive is unpacked to a
  temporary directory and every member scanned; without one, `MFV-7Z-001`
  reports the gap. One malicious sample in picklescan's own suite is
  missed on a machine with no extractor. An archive over 500MB, a failed
  listing, or an extraction that writes past the size limit is reported as
  `MFV-SKIP-003` rather than scanned.
- **Nested archives are scanned to a depth of 4.** Beyond that `MFV-SKIP-003`
  reports the gap rather than recursing.
- **`MFV-PICKLE-004` is the unknown-global bucket**, structurally the same tier
  as picklescan's `suspicious` and ModelAudit's `warning`. It is INFO by design.
  Any published false-positive figure must state whether INFO was counted.

## Formats deliberately out of scope

These are recognised as real formats but carry no code-execution surface worth
a rule in this pass. Stated here so the gap is explicit rather than silent:

- **MLflow model directories** (`MLmodel` manifest) need no rule of their own.
  The dangerous artifact an `MLmodel` names is a pickle or torch file
  (`model.pkl`, `data/model.pth`), and `scan_directory` already discovers and
  scans those by extension. Parsing the YAML manifest to re-point at them would
  add a fragile hand-rolled parser for no coverage the extension walk does not
  already provide.
- **CoreML `.mlpackage`** is protobuf plus weight blobs and executes no pickle
  on load, so it has no deserialization surface to model here.
- **JAX / Flax `.msgpack`** checkpoints are msgpack, which executes no code;
  msgpack ext-type abuse is theoretical and needs a vulnerable custom decoder
  that a checkpoint does not carry.
- **`shelve` / `dbm`** stores are platform-specific dbm backends wrapping
  pickles, rare as a model-distribution format and high effort to read
  portably. Out of scope until one shows up in the wild.
