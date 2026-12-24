

import json
import re
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from lipspeak.grid_grammar import is_valid_sentence


# ==========================================
# CONFIGURATION
# ==========================================

RAW_DIR = Path("data/raw")
ALIGNMENT_DIR = RAW_DIR / "alignments"

OUTPUT_DIR = Path("reports/alignment_audit")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FIGURE_DIR = Path("reports/figures")
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_SPEAKERS = {
    f"s{i}" for i in range(1, 24)
    if i != 21
}

EXPECTED_VIDEOS = 22000

DIGIT_MAP = {
    "zero": "z",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9"
}


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def get_speaker(path):

    for part in reversed(path.parts):

        match = re.fullmatch(
            r"s(\d+)(?:\.align)?",
            part.lower()
        )

        if match:
            return f"s{int(match.group(1))}"

    return None


def speaker_sort_key(speaker):

    return int(speaker[1:])


def read_transcript(path):

    words = []

    for line in path.read_text().splitlines():

        parts = line.strip().split()

        if len(parts) == 3:

            word = parts[2].lower()

            if word not in {"sil", "sp"}:
                words.append(word)

    return " ".join(words)


# ==========================================
# CORRECTED FILENAME VALIDATION
# ==========================================

def filename_matches_transcript(
    video_id,
    transcript
):

    words = transcript.split()

    if len(words) != 6:
        return False

    if words[4] not in DIGIT_MAP:
        return False

    expected_id = (
        words[0][0]
        + words[1][0]
        + words[2][0]
        + words[3][0]
        + DIGIT_MAP[words[4]]
        + words[5][0]
    )

    return video_id.lower() == expected_id


# ==========================================
# MAIN ALIGNMENT AUDIT
# ==========================================

def main():

    print("\n========== LIPSPEAK AI ==========")
    print("Expanded GRID Alignment Audit")

    # Remove stale mapping from a previous audit.
    mapping_path = OUTPUT_DIR / "speaker_mapping.json"

    if mapping_path.exists():
        mapping_path.unlink()

    # Verify filename encoding logic.

    assert filename_matches_transcript(
        "bbaf2n",
        "bin blue at f two now"
    )

    assert not filename_matches_transcript(
        "bbaftn",
        "bin blue at f two now"
    )

    # ======================================
    # 1. DISCOVER VIDEO SPEAKERS
    # ======================================

    video_groups = {}

    for path in RAW_DIR.iterdir():

        if not path.is_dir():
            continue

        if not re.fullmatch(
            r"s\d+",
            path.name
        ):
            continue

        videos = sorted([
            video
            for video in path.rglob("*.mpg")
            if not video.name.startswith("._")
        ])

        if videos:

            video_groups[path.name] = videos

    # ======================================
    # 2. DISCOVER ALIGNMENT SPEAKERS
    # ======================================

    alignment_groups = {}

    for path in ALIGNMENT_DIR.rglob("*.align"):

        if path.name.startswith("._"):
            continue

        speaker = get_speaker(path)

        if speaker is None:
            continue

        alignment_groups.setdefault(
            speaker,
            []
        ).append(path)

    if not video_groups or not alignment_groups:

        raise RuntimeError(
            "Missing video or alignment data."
        )

    if len(alignment_groups) < 2:

        raise RuntimeError(
            "At least two alignment speakers required."
        )

    video_speakers = sorted(
        video_groups,
        key=speaker_sort_key
    )

    alignment_speakers = sorted(
        alignment_groups,
        key=speaker_sort_key
    )

    total_videos = sum(
        len(paths)
        for paths in video_groups.values()
    )

    print("\nVideo speakers:", len(video_speakers))

    print(
        "Alignment speakers:",
        len(alignment_speakers)
    )

    print("Total videos:", total_videos)

    # ======================================
    # 3. CHECK EXPECTED DATASET
    # ======================================

    missing_speakers = sorted(
        EXPECTED_SPEAKERS - set(video_speakers),
        key=speaker_sort_key
    )

    unexpected_speakers = sorted(
        set(video_speakers) - EXPECTED_SPEAKERS,
        key=speaker_sort_key
    )

    incorrect_video_counts = {
        speaker: len(paths)
        for speaker, paths in video_groups.items()
        if len(paths) != 1000
    }

    dataset_complete = (
        total_videos == EXPECTED_VIDEOS
        and not missing_speakers
        and not unexpected_speakers
        and not incorrect_video_counts
    )

    # ======================================
    # 4. BUILD FILENAME SETS
    # ======================================

    video_ids = {
        speaker: {
            path.stem
            for path in paths
        }
        for speaker, paths in video_groups.items()
    }

    alignment_ids = {
        speaker: {
            path.stem
            for path in paths
        }
        for speaker, paths in alignment_groups.items()
    }

    # ======================================
    # 5. CHECK DUPLICATE FILES
    # ======================================

    duplicate_records = []

    for kind, groups in [
        ("video", video_groups),
        ("alignment", alignment_groups)
    ]:

        for speaker, paths in groups.items():

            duplicates = (
                len(paths)
                - len({
                    path.stem
                    for path in paths
                })
            )

            if duplicates:

                duplicate_records.append({
                    "type": kind,
                    "speaker": speaker,
                    "duplicates": duplicates
                })

    # ======================================
    # 6. CALCULATE OVERLAP MATRIX
    # ======================================

    print("\nCalculating speaker overlap matrix...")

    matrix = pd.DataFrame(
        0.0,
        index=video_speakers,
        columns=alignment_speakers
    )

    for video_speaker in video_speakers:

        for alignment_speaker in alignment_speakers:

            matched = (
                video_ids[video_speaker]
                & alignment_ids[alignment_speaker]
            )

            overlap = (
                len(matched)
                / len(video_ids[video_speaker])
            )

            matrix.loc[
                video_speaker,
                alignment_speaker
            ] = overlap

    matrix.to_csv(
        OUTPUT_DIR / "speaker_overlap_matrix.csv"
    )

    # ======================================
    # 7. IDENTIFY BEST SPEAKER MAPPING
    # ======================================

    print("Identifying speaker mappings...")

    mapping = {}
    records = []

    for video_speaker in video_speakers:

        scores = matrix.loc[
            video_speaker
        ].sort_values(
            ascending=False
        )

        best_speaker = scores.index[0]

        best_score = float(
            scores.iloc[0]
        )

        second_speaker = scores.index[1]

        second_score = float(
            scores.iloc[1]
        )

        margin = best_score - second_score

        confident = (
            best_score == 1.0
            and margin >= 0.10
        )

        if confident:

            mapping[video_speaker] = best_speaker

        records.append({

            "video_speaker": video_speaker,

            "best_alignment_speaker": best_speaker,

            "video_count": len(
                video_ids[video_speaker]
            ),

            "matched_count": len(
                video_ids[video_speaker]
                & alignment_ids[best_speaker]
            ),

            "match_rate": best_score,

            "second_best_speaker": second_speaker,

            "second_best_match_rate": second_score,

            "confidence_margin": margin,

            "confident": confident,

            "mapping_changed": (
                video_speaker != best_speaker
            )
        })

    mapping_df = pd.DataFrame(records)

    mapping_df.to_csv(
        OUTPUT_DIR / "speaker_mapping_audit.csv",
        index=False
    )

    # ======================================
    # 8. AUDIT TRANSCRIPT CONTENTS
    # ======================================

    print("Auditing transcript contents...")

    alignment_lookup = {

        (speaker, path.stem): path

        for speaker, paths in alignment_groups.items()

        for path in paths
    }

    transcript_issues = []

    audited_transcripts = 0

    for video_speaker, alignment_speaker in mapping.items():

        print(
            f"Auditing {video_speaker} "
            f"-> {alignment_speaker}"
        )

        for video in video_groups[video_speaker]:

            alignment = alignment_lookup.get(
                (
                    alignment_speaker,
                    video.stem
                )
            )

            if alignment is None:

                transcript_issues.append({

                    "speaker": video_speaker,

                    "video_id": video.stem,

                    "transcript": "",

                    "issue": "Missing alignment"
                })

                continue

            try:

                transcript = read_transcript(
                    alignment
                )

            except (OSError, UnicodeError) as error:

                transcript_issues.append({

                    "speaker": video_speaker,

                    "video_id": video.stem,

                    "transcript": "",

                    "issue": str(error)
                })

                continue

            audited_transcripts += 1

            if not is_valid_sentence(transcript):

                transcript_issues.append({

                    "speaker": video_speaker,

                    "video_id": video.stem,

                    "transcript": transcript,

                    "issue": "Invalid GRID grammar"
                })

            if not filename_matches_transcript(
                video.stem,
                transcript
            ):

                transcript_issues.append({

                    "speaker": video_speaker,

                    "video_id": video.stem,

                    "transcript": transcript,

                    "issue": "Filename/transcript mismatch"
                })

    # ======================================
    # 9. SAVE TRANSCRIPT AND DUPLICATE REPORTS
    # ======================================

    pd.DataFrame(

        transcript_issues,

        columns=[
            "speaker",
            "video_id",
            "transcript",
            "issue"
        ]

    ).to_csv(

        OUTPUT_DIR / "transcript_issues.csv",

        index=False
    )

    pd.DataFrame(

        duplicate_records,

        columns=[
            "type",
            "speaker",
            "duplicates"
        ]

    ).to_csv(

        OUTPUT_DIR / "duplicate_files.csv",

        index=False
    )

    # ======================================
    # 10. VERIFY MAPPING INTEGRITY
    # ======================================

    unique_mapping = (

        len(set(mapping.values()))

        == len(mapping)
    )

    all_confident = (

        len(mapping)

        == len(video_speakers)
    )

    audit_passed = (

        dataset_complete

        and all_confident

        and unique_mapping

        and audited_transcripts == total_videos

        and not transcript_issues

        and not duplicate_records
    )

    # ======================================
    # 11. GENERATE AUDIT SUMMARY
    # ======================================

    summary = {

        "video_speakers": len(video_speakers),

        "alignment_speakers": len(
            alignment_speakers
        ),

        "total_videos": total_videos,

        "dataset_complete": dataset_complete,

        "missing_speakers": missing_speakers,

        "unexpected_speakers": unexpected_speakers,

        "incorrect_video_counts": incorrect_video_counts,

        "confident_mappings": len(mapping),

        "changed_mappings": int(
            mapping_df["mapping_changed"].sum()
        ),

        "unique_mapping": unique_mapping,

        "audited_transcripts": audited_transcripts,

        "transcript_issues": len(
            transcript_issues
        ),

        "duplicate_file_groups": len(
            duplicate_records
        ),

        "audit_passed": audit_passed,

        "speaker_mapping": mapping
    }

    with open(

        OUTPUT_DIR / "alignment_audit_summary.json",

        "w"

    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    # Save the approved mapping only when
    # all automated checks pass.

    if audit_passed:

        with open(
            mapping_path,
            "w"
        ) as file:

            json.dump(
                mapping,
                file,
                indent=4
            )

    # ======================================
    # 12. GENERATE ALIGNMENT HEATMAP
    # ======================================

    print("\nGenerating alignment heatmap...")

    plt.figure(
        figsize=(19, 12)
    )

    sns.heatmap(

        matrix * 100,

        cmap="YlGnBu",

        vmin=0,

        vmax=100,

        linewidths=0.3,

        cbar_kws={
            "label": "Filename overlap (%)"
        }
    )

    plt.xlabel(
        "Alignment Speaker"
    )

    plt.ylabel(
        "Video Speaker"
    )

    plt.title(
        "LipSpeak AI - Speaker Alignment Audit"
    )

    plt.tight_layout()

    plt.savefig(

        FIGURE_DIR / "speaker_alignment_heatmap.png",

        dpi=150
    )

    plt.close()

    # ======================================
    # 13. DISPLAY FINAL RESULTS
    # ======================================

    print("\n========== SPEAKER MAPPING ==========")

    print(

        mapping_df[

            [
                "video_speaker",
                "best_alignment_speaker",
                "matched_count",
                "match_rate",
                "confident"
            ]

        ].to_string(index=False)
    )

    print("\n========== AUDIT SUMMARY ==========")

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    if audit_passed:

        print("\nAlignment audit PASSED.")

    else:

        print("\nAlignment audit requires review.")

    print("\nReports saved to:", OUTPUT_DIR)

    print("Figures saved to:", FIGURE_DIR)


if __name__ == "__main__":

    main()
