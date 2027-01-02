#!/bin/zsh
set -eu
cd "${0:A:h}/.."
ROOT_DIR="$PWD"
CHECK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/sleeve-checks.XXXXXX")"
# every check works in this folder; it is removed when all checks pass and kept when one fails
mkdir "$CHECK_DIR/tmp"; export TMPDIR="$CHECK_DIR/tmp/"
runtime="$ROOT_DIR/Sleeve.app/Contents/Resources/ImageRuntime"
if [[ ! -x "$runtime/bin/python3.11" ]]; then
    runtime="$CHECK_DIR/ImageRuntime"
    zsh scripts/bundle-runtime.sh "$runtime"
fi
RUNTIME_PY="$runtime/bin/python3.11"
unset PYTHONHOME PYTHONPATH __PYVENV_LAUNCHER__
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 SLEEVE_IMAGE_PYTHON="$RUNTIME_PY"
"$RUNTIME_PY" -IB scripts/verify-runtime.py
text_runtime="$ROOT_DIR/Sleeve.app/Contents/Resources/TextRuntime"
if [[ ! -x "$text_runtime/node" ]]; then
    text_runtime="$CHECK_DIR/TextRuntime"
    zsh scripts/bundle-text-runtime.sh "$text_runtime"
fi
"$RUNTIME_PY" -IB scripts/verify-text-runtime.py "$text_runtime"
export SLEEVE_CD_OCR_DIR="$text_runtime"
"$RUNTIME_PY" Tests/check_reference_inputs.py
"$RUNTIME_PY" Tests/check_image_runtime.py
"$RUNTIME_PY" Tests/check_names.py
"$RUNTIME_PY" Tests/check_placement.py
"$RUNTIME_PY" Tests/check_arrange.py
"$RUNTIME_PY" Tests/check_vinyl_arrangement_evidence.py
"$RUNTIME_PY" Tests/check_vinyl_side_boundaries.py
"$RUNTIME_PY" Tests/check_scan_order.py
"$RUNTIME_PY" Tests/check_scan_resume.py
"$RUNTIME_PY" Tests/check_output_integrity.py
"$RUNTIME_PY" Tests/check_booklet_resume.py
"$RUNTIME_PY" Tests/check_booklet_credits.py
"$RUNTIME_PY" Tests/check_booklet_straight_recovery.py
"$RUNTIME_PY" Tests/check_booklet_recovery_audit.py
"$RUNTIME_PY" Tests/check_booklet_small_straight.py
"$RUNTIME_PY" Tests/check_booklet_rectify.py
"$RUNTIME_PY" Tests/check_booklet_direction.py
"$RUNTIME_PY" Tests/check_booklet_order.py
"$RUNTIME_PY" Tests/check_booklet_visible_edge.py
"$RUNTIME_PY" Tests/check_booklet_mask.py
"$RUNTIME_PY" Tests/check_edge_line.py
"$RUNTIME_PY" Tests/check_paper_edge.py
"$RUNTIME_PY" Tests/check_label_side_cold.py
"$RUNTIME_PY" Tests/check_label_tight_scan.py
"$RUNTIME_PY" Tests/check_label_texture_edge.py
"$RUNTIME_PY" Tests/check_slots_refine.py
"$RUNTIME_PY" Tests/check_derived_files.py
"$RUNTIME_PY" Tests/check_insert_sheets.py
"$RUNTIME_PY" Tests/check_barcode_read.py
"$RUNTIME_PY" Tests/check_upright_numbering.py
"$RUNTIME_PY" Tests/check_disc_loose_edge.py
"$RUNTIME_PY" Tests/check_label_from_side_size.py
"$RUNTIME_PY" Tests/check_label_side_tracks.py
"$RUNTIME_PY" Tests/check_white_paper_on_lid.py
"$RUNTIME_PY" Tests/check_label_level_rim.py
"$RUNTIME_PY" Tests/check_same_record_size.py
"$RUNTIME_PY" Tests/check_vinyl_final_review.py
"$RUNTIME_PY" Tests/check_vinyl_export.py
"$RUNTIME_PY" Tests/check_vinyl_print_guard.py
"$RUNTIME_PY" Tests/check_vinyl_pale_margin.py
"$RUNTIME_PY" Tests/check_vinyl_automatic.py
"$RUNTIME_PY" Tests/check_vinyl_label_retry.py
"$RUNTIME_PY" Tests/check_colour_heic_reference.py
"$RUNTIME_PY" Tests/check_fast_reading_note.py
"$RUNTIME_PY" Tests/check_prepare_reading.py
"$RUNTIME_PY" Tests/check_name_template.py
"$RUNTIME_PY" Tests/check_reprocess_cd.py
"$RUNTIME_PY" Tests/check_single_final_review.py
"$RUNTIME_PY" Tests/check_reprocess_size.py
"$RUNTIME_PY" Tests/check_colour_panel.py
"$RUNTIME_PY" Tests/check_icc.py
"$RUNTIME_PY" Tests/check_legacy.py
"$RUNTIME_PY" Tests/check_input_fallback.py
"$RUNTIME_PY" Tests/check_cd_sorting.py
"$RUNTIME_PY" Tests/check_cd_assignment_evidence.py
"$RUNTIME_PY" Tests/check_frame_limited_maxi.py
"$RUNTIME_PY" Tests/check_cd_shapes.py
"$RUNTIME_PY" Tests/check_cd_upright.py
"$RUNTIME_PY" Tests/check_disc_print_deadline.py
"$RUNTIME_PY" Tests/check_cd_print_rules.py
"$RUNTIME_PY" Tests/check_photo_title_level.py
"$RUNTIME_PY" Tests/check_cd_opencv.py
"$RUNTIME_PY" Tests/check_cd_paper_edge.py
"$RUNTIME_PY" Tests/check_source_checks.py "$CHECK_DIR/source-evidence"
"$RUNTIME_PY" Tests/check_cd_coloured_paper.py
"$RUNTIME_PY" Tests/check_maxi_final.py
"$RUNTIME_PY" Tests/check_maxi_print.py
"$RUNTIME_PY" Tests/check_card_final_evidence.py
"$RUNTIME_PY" Tests/check_paper_border_review.py
"$RUNTIME_PY" Tests/check_card_transition.py
"$RUNTIME_PY" Tests/check_card_print_band.py
"$RUNTIME_PY" Tests/check_paper_text.py
"$RUNTIME_PY" Tests/check_maxi_shared_fold.py
"$RUNTIME_PY" Tests/check_foldout_panels.py
"$RUNTIME_PY" Tests/facts/line_sources.py
"$RUNTIME_PY" Tests/facts/text_orientation.py
for check in glass_marks print_readback spindle_backing spindle_visible_rim sticker_heading_ocr vinyl_dark_fold vinyl_faint_edges vinyl_label_rim vinyl_ocr_isolation vinyl_plain_seam vinyl_print_names vinyl_source_refinements vinyl_sticker_fringe; do
 "$RUNTIME_PY" "Tests/check_${check}.py"
done
for check in bridge audits progress cancel circle_edit memory scratch scratch_work release_advice blend fields handoff preview_cache workers facts_fixes source_checks label_material label_orientation paper_detail; do
 "$RUNTIME_PY" "Tests/check_${check}.py" "$CHECK_DIR/$check"
done
mkdir -p "$CHECK_DIR/Checks.app/Contents/MacOS"
test_resources="$CHECK_DIR/Checks.app/Contents/Resources"
/usr/bin/rsync -a --exclude __pycache__ "$ROOT_DIR/Resources/" "$test_resources/"
ln -s "$runtime" "$test_resources/ImageRuntime"
ln -s "$text_runtime" "$test_resources/TextRuntime"
cp "$test_resources/Tools/cd_ocr/dispatch" "$test_resources/Tools/sleeve_ocr"
chmod 755 "$test_resources/Tools/sleeve_ocr"
cat > "$CHECK_DIR/Checks.app/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?><plist version="1.0"><dict><key>CFBundleExecutable</key><string>Checks</string><key>CFBundleIdentifier</key><string>com.repriselabs.sleeve.checks</string><key>CFBundlePackageType</key><string>APPL</string></dict></plist>
PLIST
/usr/bin/swiftc -swift-version 5 -O -parse-as-library Source/StudioLegacy.swift Source/StudioModel.swift Source/StudioProjects.swift Source/StudioEditing.swift Source/StudioDiscovery.swift Source/StudioColour.swift Source/StudioArrange.swift Source/StudioRelease.swift Source/StudioDiscogsSettings.swift Tests/ProjectQueueChecks.swift -o "$CHECK_DIR/Checks.app/Contents/MacOS/Checks" -framework SwiftUI -framework AppKit
"$CHECK_DIR/Checks.app/Contents/MacOS/Checks" "$CHECK_DIR/project-queue"
/usr/bin/swiftc -swift-version 5 -O -parse-as-library Source/StudioLegacy.swift Source/StudioModel.swift Source/StudioProjects.swift Source/StudioEditing.swift Source/StudioDiscovery.swift Source/StudioColour.swift Source/StudioArrange.swift Source/StudioRelease.swift Source/StudioDiscogsSettings.swift Tests/EditingChecks.swift -o "$CHECK_DIR/Checks.app/Contents/MacOS/Checks" -framework SwiftUI -framework AppKit
# This check exercises edit state and file handling. OCR behavior is covered by the dedicated reading checks.
mkdir "$CHECK_DIR/editing-tmp"
touch "$CHECK_DIR/editing-tmp/sleeve-ocr-unavailable"
TMPDIR="$CHECK_DIR/editing-tmp/" "$CHECK_DIR/Checks.app/Contents/MacOS/Checks" "$CHECK_DIR/editing"
/usr/bin/swiftc -swift-version 5 -O -parse-as-library Source/StudioLegacy.swift Source/StudioModel.swift Source/StudioProjects.swift Source/StudioEditing.swift Source/StudioDiscovery.swift Source/StudioColour.swift Source/StudioArrange.swift Source/StudioRelease.swift Source/StudioDiscogsSettings.swift Tests/ColourWorkflowChecks.swift -o "$CHECK_DIR/Checks.app/Contents/MacOS/Checks" -framework SwiftUI -framework AppKit
"$CHECK_DIR/Checks.app/Contents/MacOS/Checks" "$CHECK_DIR/colour-workflow"
/usr/bin/swiftc -swift-version 5 -O -parse-as-library Source/StudioLegacy.swift Source/StudioModel.swift Source/StudioProjects.swift Source/StudioEditing.swift Source/StudioDiscovery.swift Source/StudioColour.swift Source/StudioArrange.swift Source/StudioRelease.swift Source/StudioDiscogsSettings.swift Tests/ModelChecks.swift -o "$CHECK_DIR/Checks.app/Contents/MacOS/Checks" -framework SwiftUI -framework AppKit
"$CHECK_DIR/Checks.app/Contents/MacOS/Checks" "$CHECK_DIR/model"
rm -rf "$CHECK_DIR"
print "Checks passed."
