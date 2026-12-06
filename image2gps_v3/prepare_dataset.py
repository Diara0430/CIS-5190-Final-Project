
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ExifTags
from sklearn.model_selection import GroupShuffleSplit


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
COLUMNS = ["image_path", "Latitude", "Longitude"]


def gps_to_decimal(values, direction):
    "Convert EXIF GPS coordinates from degrees/minutes/seconds to decimal."
    degrees, minutes, seconds = [float(v) for v in values]
    decimal = degrees + minutes / 60 + seconds / 3600

    if isinstance(direction, bytes): #if is byte type, get string
        direction = direction.decode("ascii").strip("\x00") 

    if direction not in ("N", "S", "E", "W"):
        raise ValueError(f"Unexpected GPS direction: {direction}")
    if direction in ["S", "W"]:
        decimal = -decimal

    return decimal


def extract_gps(root):
    "Read GPS from each original photo without modifying the image."
    records = []
    failed_images = []

    for area in ["A", "B", "C"]:
        area_folder = root / area
        if not area_folder.is_dir():
            print(f"Warning: area folder not found: {area_folder}")
            continue

        # all the images go through
        for image_path in sorted(area_folder.rglob("*")):
            # determine whether the format is right
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            try:
                with Image.open(image_path) as img:
                    exif = img.getexif()
                    gps = exif.get_ifd(ExifTags.IFD.GPSInfo)

                    if not all(k in gps for k in [1, 2, 3, 4]): # to see whether the data is complete
                        failed_images.append((str(image_path), "Missing GPS"))
                        continue

                    latitude = gps_to_decimal(gps[2], gps[1])
                    longitude = gps_to_decimal(gps[4], gps[3])

                    records.append({
                        "image_path": str(image_path.relative_to(root)),
                        "Latitude": latitude,
                        "Longitude": longitude,
                    })

            except Exception as error:
                failed_images.append((str(image_path), str(error)))

    df = pd.DataFrame(  # convert to dataframe (2D)
        records,
        columns=COLUMNS,
    )
    return df, failed_images


def clean_data(df, root):
    "Remove unusable GPS records and file paths."
    # Remove missing and duplicate records
    df = df.dropna(subset=["image_path", "Latitude", "Longitude"])
    df = df.drop_duplicates(subset=["image_path"]).copy()

    # Validate GPS coordinates
    valid_lat = df["Latitude"].between(-90, 90)
    valid_lon = df["Longitude"].between(-180, 180)
    valid_gps = (df["Latitude"] != 0) | (df["Longitude"] != 0)

    # Check image paths
    valid_path = df["image_path"].apply(lambda p: (root / p).is_file())

    # Keep valid records
    df = df[valid_lat & valid_lon & valid_gps & valid_path].copy()
    return df.reset_index(drop=True) #the updated version of the data


def split_data(df):
    "Assign entire 30-meter geographic blocks to train or validation."
    if len(df) < 2:
        raise ValueError("At least two valid images are required")

    # Convert GPS differences to approximate meters
    lat0 = df["Latitude"].min()
    lon0 = df["Longitude"].min()

    meters_per_lat = 111195
    meters_per_lon = meters_per_lat * np.cos(np.radians(lat0))

    x = (df["Longitude"] - lon0) * meters_per_lon
    y = (df["Latitude"] - lat0) * meters_per_lat

    # Group images into 30-meter spatial blocks
    block_x = np.floor(x / 30).astype(int)
    block_y = np.floor(y / 30).astype(int)

    df = df.copy()
    df["block_id"] = block_x.astype(str) + "_" + block_y.astype(str)
    if df["block_id"].nunique() < 2:
        raise ValueError("Need at least two spatial blocks for splitting")

    # Split by spatial blocks
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42,
    )

    splits = splitter.split(df, groups=df["block_id"]) #generator object, not a list, so we need to use next() to get the first split
    result = next(splits)  # the plan for division, split the data into two parts, one for training and one for validation

    train_idx = result[0]
    val_idx = result[1]

    train_df = df.iloc[train_idx].copy()  # split the one df to two, the first is train_df
    val_df = df.iloc[val_idx].copy()  # the second is val_df
    return train_df, val_df


def main():
    parser = argparse.ArgumentParser(description=__doc__) #construct a tool to receive command line arguments, description is the docstring of the function
    parser.add_argument("--data-root", type=Path, required=True) #the path to the data root folder, which is required
    parser.add_argument("--use-existing-metadata", action="store_true") #whether use the existing metadata.csv file, if not, extract the GPS from the images
    args = parser.parse_args() #understand the command line arguments and store them in args

    root = args.data_root.expanduser().resolve()  #resolve the path to the data root folder, expanduser() will expand the ~ to the home directory, resolve() will get the absolute path
    if not root.is_dir(): #whether the path is a directory, if not, raise an error
        parser.error(f"Data folder does not exist: {root}")

    output_dir = root / "v3_processed"
    output_dir.mkdir(parents=True, exist_ok=True) #create the output folder if it does not exist, parents=True will create the parent directories if they do not exist, exist_ok=True will not raise an error if the directory already exists

    if args.use_existing_metadata:
        df = pd.read_csv(root / "metadata.csv")
        failed_images = []
    else:
        df, failed_images = extract_gps(root)

    print("Successfully processed:", len(df))
    print("Failed images:", len(failed_images))
    pd.DataFrame(failed_images, columns=["image_path", "reason"]).to_csv(
        output_dir / "failed_images.csv", index=False
    ) #save the failed images to a csv file, with two columns: image_path and reason, index=False will not save the index column to the csv file

    df = clean_data(df, root) 
    if df.empty:
        raise ValueError("No valid GPS-labeled images found")
    train_df, val_df = split_data(df)

    # Save the CSV files
    df[COLUMNS].to_csv(output_dir / "metadata.csv", index=False)
    train_df[COLUMNS].to_csv(output_dir / "train.csv", index=False)
    val_df[COLUMNS].to_csv(output_dir / "val.csv", index=False)

    print("CSV saved to:", output_dir)
    print("Training images:", len(train_df))
    print("Validation images:", len(val_df))
    print("Total images:", len(train_df) + len(val_df))
    print(df[COLUMNS].head().to_swtring(index=False))


if __name__ == "__main__":
    main()
