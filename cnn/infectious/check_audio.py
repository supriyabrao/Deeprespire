import pandas as pd
import soundfile as sf
from collections import Counter

MANIFEST = r"D:\infectious\infection_manifest.csv"

df = pd.read_csv(MANIFEST)

sample_rates = Counter()
channels = Counter()
errors = []

duration_by_class = Counter()

for i, row in df.iterrows():

    path = row["file_path"]
    disease = row["disease"]

    try:
        info = sf.info(path)

        sample_rates[info.samplerate] += 1
        channels[info.channels] += 1
        duration_by_class[disease] += info.duration

    except Exception as e:
        errors.append((path, str(e)))


print("\n========================================")
print("AUDIO QUALITY CHECK")
print("========================================")

print("\nTotal files:", len(df))
print("Readable files:", len(df) - len(errors))
print("Unreadable files:", len(errors))

print("\n========== SAMPLE RATES ==========")
for rate, count in sample_rates.most_common():
    print(f"{rate} Hz : {count}")

print("\n========== CHANNELS ==========")
for ch, count in channels.most_common():
    print(f"{ch} channel(s) : {count}")

print("\n========== DURATION BY CLASS ==========")

for disease, duration in duration_by_class.items():
    print(
        f"{disease:12s}: "
        f"{duration:.2f} sec "
        f"({duration/3600:.2f} hours)"
    )

if errors:
    print("\n========== UNREADABLE FILES ==========")

    for path, error in errors[:20]:
        print(path)
        print(error)

print("\n========================================")
print("CHECK COMPLETE")
print("========================================")