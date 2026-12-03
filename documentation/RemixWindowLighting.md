# Window and street lamp lighting

Enable `rtx.windowLight.enabled` in Game Setup > Step 2: Parameter Tuning > Window Lighting. It
defaults off. This module gates an existing opaque material's emission; the
material must already have an emissive color/texture and nonzero intensity.
It does not create point lights or replace the emission texture.

## Matching

Each list contains case-insensitive name fragments separated by semicolons
or line breaks. The lists match replacement albedo filenames and original texture
names from schema 1 DffCapture JSON under `logs/DffDrawCalls` next to the game
executable (its parent for a `.trex` host). Ambiguous original names are skipped.
The captured original texture hash survives replacement and retained reuse.
Use the wetness menu's capture-map reload button after changing capture files.

| List | Configuration key | Lighting behavior |
| --- | --- | --- |
| Window lighting | `rtx.windowLight.textureNames` | Randomize each connected island and UV tile. |
| Street lamps | `rtx.windowLight.streetLampTextureNames` | Switch lamps as a group and preserve their original emission footprint. |
| UV grid | `rtx.windowLight.uvGridTextureNames` | Share one random on/off value across all matching geometry using the same UV tile. |

Drag a name chip to any of the other lists to move it. Street lamp lighting is
controlled by `rtx.windowLight.streetLampsEnabled`, which defaults off. Enabled
street lamp matches have highest priority, followed by UV grid and regular
window matches. Eye materials are excluded from all three lists.

UV grid tiles use signed integer coordinates computed by flooring the mesh's
interpolated UV0 at the surface hit, before texture transforms or displacement.
Each tile covers one UV unit in both directions.
When randomization is enabled, matching surfaces in the same tile share a hash
of the tile coordinates and the current night's seed, even across separate meshes.
The result is a binary multiplier on the authored emissive intensity. A lit
tile uses the original intensity and an unlit tile uses zero. For example, all
matched surfaces in U1 V1 light up together when that tile is on, and the
surfaces in U1 V2 stay dark when that tile is off. A triangle crossing a tile
boundary can light up on one side of that boundary.

## Host clock

Send UTF-8 values using `remixapi_Interface.SetGameValue`. The existing x86
bridge forwards these keys; no C ABI change is required.

| Key | Value |
| --- | --- |
| `__window.hour` | Finite decimal game hour, wrapped into 0..24 |
| `__window.day` | Unsigned 32-bit calendar day, incremented at midnight |
| `__window.badweather` | `0`/`1`, `false`/`true` or `False`/`True` |

Malformed updates preserve the last valid value. Keys are independent; publish
all three on startup and after loading a save. RemixCoreVC sends changed values
and retries failed API writes. Missing time uses a constant lit ratio and keeps
lamps on; missing day uses the manual `nightSeed` alone.

`startHour` and `endHour` define a night that may cross midnight. The lit share
starts at `litRatio` and falls linearly to zero at the end. Outside the interval,
windows and lamps are off, except that bad weather enables lamps. Equal start
and end hours select a constant night. `nightSeed` changes the random pattern.
For a night crossing midnight the preceding day's ordinal remains in use after
midnight, so the pattern does not reshuffle until the next evening. The active
night ordinal stays stable if the time and day updates arrive separately. A new
evening can get a new pattern even when a scripted clock did not advance the date.

**Randomize Lighting** is checked by default and applies the lit share
to both window lists. Uncheck it to switch on all matching windows during the
night interval and turn them off at dawn. The equivalent configuration is
`rtx.windowLight.syncWithStreetLamps = True`. Both window lists use game time in
either mode. The bad-weather override only applies to street lamps.

## Implementation and limits

The 256-byte surface record remains unchanged in size. Bits 15..16 of data13.z
store classification. The island class uses non-eye data15.xy for island offset
and stable hash. UV grid classification requires only the tile at the hit and the
night seed.
Eye origins, SCCR shell slots and wetness bits keep their original layout.
Offsets belong to each uploaded surface slot, including split meshes, rather
than being overwritten on a shared CPU instance. Serial, parallel, incremental
and GPU point-instancer uploads all use the same record format.

Island roots join triangles across a complete shared edge. Both endpoints must
match in object-space position and raw UV, allowing reversed endpoint order and
duplicated vertex indices. Matching uses neighboring spatial buckets followed by
actual distance comparisons. The position tolerance is 1e-5 times the median
valid edge length, capped per candidate at 1e-4 times its shorter edge. UV tolerance
is 1e-5 per component. These tolerances do not grow with absolute world position.
Faces must have consistent, nearly coplanar normals and opposite third vertices
across the edge. Corner-only contacts, UV seams, overlapping faces and ambiguous
non-manifold edges remain separate.

Roots are cached by position, UV and index content, primitive topology, buffer
formats, strides, offsets and CPU-readable span lengths. Newly readable buffers
retry an earlier fallback. Float32 positions and UVs and uint16/uint32 indices
are read with byte bounds checks. Triangle lists, strips and fans use the same
primitive ordering as the renderer, retaining degenerate primitive slots.
Malformed triangles never contribute a partial edge. Excessive candidate counts
or unsafe numerical ranges conservatively retain separate triangle roots.

Unmappable or unsupported source formats still fall back to one island per
triangle. GPU-only vertex-shader output cannot be replaced with its untransformed
input to infer connectivity. No synchronous GPU readback is added. In island
mode the shader also adds the integer tile of its transformed, interpolated UV
to the random identity, preserving independent windows in repeated wall textures.

`[WindowTopology] built` and `fallback` log lines report the source geometry hash,
triangle/group counts, matched/ambiguous edges, tolerances and buffer readability.
They use the existing logger repeat limit. Status values are 0 complete,
1 missing positions, 2 missing UVs, 3 missing indices, 4 unsupported layout,
5 partially invalid triangles, 6 candidate limit and 7 numerical range limit.
Fallback lines may describe partially usable data: valid triangles can still
form groups when only some triangles are malformed.

The emission gate is a small uniform branch and integer hash in the existing
material evaluator; it does not introduce a new tracing pass or texture read.
The larger wetness shader variants remain independently selectable. No
performance improvement is claimed without a scene benchmark.

## Validation

`test_window_light` covers midnight/day changes, missing clock values, lamp
weather override in both randomization modes, all packed class values, list
precedence and changes, duplicated vertices, 16/32-bit indices and truncated
buffers. `test_window_topology` covers duplicated
quad vertices with position/UV perturbations, adjacent bucket boundaries, UV
seams, corner-only contacts, overlapping/non-manifold faces, triangle strips/fans,
malformed buffers and conservative limits. `tests/rtx/apps/D3D9WindowLighting`
contains the GPU fixture: eight independent quads in one retained D3D9 draw.
The migration validation manifest records which GPU/bridge cases were run.
