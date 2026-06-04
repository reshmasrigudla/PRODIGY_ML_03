import os
import tensorflow as tf
import tensorflow_datasets as tfds

print("🔄 Reading local dataset configuration...")

# Tell TensorFlow Datasets to look directly in the parent directory of this folder
# Since your files are inside a folder path like 'cats_vs_dogs/4.0.1/', we set the data_dir to the current directory's parent
current_dir = os.getcwd()
parent_dir = os.path.dirname(current_dir)

try:
    # Load dataset using your local tfrecord shards
    dataset, info = tfds.load(
        'cats_vs_dogs', 
        data_dir=parent_dir, 
        with_info=True, 
        as_supervised=True
    )
    train_dataset = dataset['train']

    # Create destination directories for JPGs
    output_dir = "./extracted_photos"
    os.makedirs(f"{output_dir}/cat", exist_ok=True)
    os.makedirs(f"{output_dir}/dog", exist_ok=True)

    print("📸 Extracting 200 sample images... Please wait.")

    # Loop and decode binary shards into JPG images
    for i, (image, label) in enumerate(train_dataset.take(200)):
        label_name = "cat" if label.numpy() == 0 else "dog"
        encoded_image = tf.io.encode_jpeg(image)
        file_path = f"{output_dir}/{label_name}/{label_name}_{i}.jpg"
        tf.io.write_file(file_path, encoded_image)

    print(f"\n✅ Success! Your photos are ready in: {os.path.abspath(output_dir)}")

except Exception as e:
    print(f"\n❌ Error loading dataset: {e}")
    print("Make sure you run the script from inside the '4.0.1' terminal folder.")