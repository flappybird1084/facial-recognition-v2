import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import make_grid
from torch.utils.data import Dataset  # <-- add this import
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
from tqdm import tqdm
import argparse
from flask import Flask, request, render_template, jsonify, redirect, url_for
import base64
from io import BytesIO
import uuid

# Configure TensorFlow to not pre-allocate GPU memory
import tensorflow as tf
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        # Prevent TensorFlow from pre-allocating GPU memory
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        # Memory growth must be set before GPUs have been initialized
        print(f"TensorFlow GPU configuration error: {e}")

from mtcnn import MTCNN
import cv2

# Hyperparameters
learning_rate = 1e-3
batch_size = 64
epochs = 10
latent_dim = 128
#device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
device=torch.device('cpu')

# Transformation for images
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

class ImageDataset(Dataset):
    """Simple image loader that returns images and their person names from folder structure."""
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        # Gather all image files recursively and map to person names from folder structure
        self.image_paths = []
        self.person_names = []
        
        for root, dirs, files in os.walk(root_dir):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_path = os.path.join(root, file)
                    self.image_paths.append(img_path)
                    # Extract person name from the parent folder name
                    person_name = os.path.basename(os.path.dirname(img_path))
                    self.person_names.append(person_name)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        img = Image.open(img_path).convert('RGB')
        person_name = self.person_names[idx]
        if self.transform:
            img = self.transform(img)
        # Return the image tensor and the person name as the label
        return img, person_name


class VAE(nn.Module):
    def __init__(self, latent_dim=128, input_channels=3, input_size=256):
        super(VAE, self).__init__()
        self.latent_dim = latent_dim
        self.input_channels = input_channels
        self.input_size = input_size

        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, 32, 4, 2, 1),   # 256 → 128
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1),              # 128 → 64
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1),             # 64 → 32
            nn.ReLU(),
            nn.Conv2d(128, 256, 4, 2, 1),            # 32 → 16
            nn.ReLU(),
            nn.Conv2d(256, 512, 4, 2, 1),            # 16 → 8
            nn.ReLU()
        )
        
        # Calculate output spatial size after conv stack
        self.num_conv = 5
        self.outH = self.input_size // (2 ** self.num_conv)
        self.outW = self.outH
        self.enc_features = 512 * self.outH * self.outW

        # FC layers to latent space
        self.fc_mu = nn.Linear(self.enc_features, latent_dim)
        self.fc_logvar = nn.Linear(self.enc_features, latent_dim)

        # Decoder
        self.fc_decode = nn.Linear(latent_dim, self.enc_features)
        self.decoder = nn.Sequential(
            nn.Unflatten(1, (512, self.outH, self.outW)),
            nn.ConvTranspose2d(512, 256, 4, 2, 1),  # 8 → 16
            nn.ReLU(),
            nn.ConvTranspose2d(256, 128, 4, 2, 1),  # 16 → 32
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),   # 32 → 64
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),    # 64 → 128
            nn.ReLU(),
            nn.ConvTranspose2d(32, input_channels, 4, 2, 1),  # 128 → 256
            nn.Tanh()  # output in [-1, 1]
        )

    def encode(self, x):
        h = self.encoder(x)               # shape: (N, 512, outH, outW)
        h = torch.flatten(h, start_dim=1) # shape: (N, 512*outH*outW)
        mu    = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = self.fc_decode(z)            # shape: (N, 512*outH*outW)
        return self.decoder(h)
      
    def reconstruct(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z)

    # def get_embeddings(self, x):
    #     # Get the final layer embeddings which represent the compressed representation
    #     h = self.encoder(x)               # shape: (N, 512, outH, outW)
    #     h = torch.flatten(h, start_dim=1) # shape: (N, 512*outH*outW)
    #     return h  # Return the final encoded representation
    def get_embeddings(self,x):
        # Get the final layer embeddings which represent the compressed representation
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
    
        return z
    def distance_to_embeddings(self, embedding, all_embeds_list):
        distances = []
        for embed in all_embeds_list:
            # Compute the L2 distance (Euclidean distance)
            distance = torch.norm(embedding - embed, dim=1)
            distances.append(distance.item())  # Get the scalar value
        return distances


def detect_faces_in_image(image):
    """
    Detect faces in an image using MTCNN
    Returns list of face bounding boxes and keypoints
    """
    # Convert PIL image to numpy array
    img_array = np.array(image)
    
    # Detect faces
    faces = face_detector.detect_faces(img_array)
    
    return faces


def extract_face_from_bbox(image, bbox, required_size=(256, 256)):
    """
    Extract face from bounding box and resize to required size
    """
    # Convert PIL image to numpy array
    img_array = np.array(image)
    
    x, y, width, height = bbox['box']
    x, y = abs(x), abs(y)
    
    # Sometimes the bounding box might extend beyond the image boundaries
    h, w = img_array.shape[:2]
    x2, y2 = min(x + width, w), min(y + height, h)
    x, y = max(0, x), max(0, y)
    
    # Extract face
    face = img_array[y:y2, x:x2]
    
    # Convert back to PIL Image
    face_img = Image.fromarray(face)
    
    # Resize face to required size
    face_img = face_img.resize(required_size)
    
    return face_img

# Initialize Flask app
app = Flask(__name__)
app.secret_key = 'your_secret_key_here'  # Change this to a random secret key

# Initialize face detector
face_detector = MTCNN(device="CPU:0")

# Global variables for model and embeddings
model = None
embeddings_db = []

# Store image names by index for editing
image_names_db = []  # Maps index to editable name

def load_model():
    global model
    
    model = VAE(latent_dim=latent_dim).to(device)
    model.load_state_dict(torch.load('./checkpoints/checkpoint_epoch_10.pth', map_location=device)['model_state_dict'])
    model.eval()
    print("Model loaded successfully.")
    return True

def load_embeddings():
    global embeddings_db, image_names_db
    # Replace the CelebA dataset with the new ImageDataset.
    # Point `root_dir` to the folder containing your images.
    dataset_root = './images'   # <-- adjust to your image folder
    test_dataset = ImageDataset(root_dir=dataset_root, transform=transform)
    print(f"Found {len(test_dataset)} images in {dataset_root}")
    test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=1)

    embeddings_db = []
    image_names_db = []
    
    with torch.no_grad():
        for i, (img, person_name) in enumerate(test_dataloader):
            if i >= 20:  # demo limit
                break
            img = img.to(device)
            emb = model.get_embeddings(img)
            embeddings_db.append(emb)
            # Store person name from folder structure
            image_names_db.append(person_name)

    print(f"Loaded {len(embeddings_db)} embeddings for comparison.")


def load_face_embeddings():
    """
    Specialized function to load embeddings for faces (not full images).
    This could be used if you want to preprocess face images specifically.
    """
    global embeddings_db, image_names_db
    dataset_root = './images'   # <-- adjust to your image folder
    test_dataset = ImageDataset(root_dir=dataset_root, transform=transform)
    print(f"Found {len(test_dataset)} face images in {dataset_root}")
    test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=1)

    embeddings_db = []
    image_names_db = []
    
    with torch.no_grad():
        for i, (img, person_name) in enumerate(test_dataloader):
            if i >= 20:  # demo limit
                break
            img = img.to(device)
            emb = model.get_embeddings(img)
            embeddings_db.append(emb)
            # Store person name from folder structure
            image_names_db.append(person_name)

    print(f"Loaded {len(embeddings_db)} face embeddings for comparison.")

def save_uploaded_image(image, original_filename):
    """Save uploaded image to the images folder with a unique name"""
    # Generate a unique filename
    name, ext = os.path.splitext(original_filename)
    unique_name = f"{name}_{uuid.uuid4().hex[:8]}{ext}"
    save_path = os.path.join('./images', unique_name)
    
    # Save the image
    image.save(save_path)
    
    # Add to the embeddings database
    img_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        emb = model.get_embeddings(img_tensor)
    
    embeddings_db.append(emb)
    image_names_db.append(unique_name)  # Add the filename to names database
    
    print(f"Image saved to {save_path}")
    return unique_name

def delete_image_by_index(index):
    """Delete an image by its index from both database and file system"""
    if index < 0 or index >= len(image_names_db):
        return False, "Invalid index"
    
    # Get the filename to delete
    filename = image_names_db[index]
    file_path = os.path.join('./images', filename)
    
    # Remove from embeddings and names lists
    embeddings_db.pop(index)
    image_names_db.pop(index)
    
    # Delete the actual file
    if os.path.exists(file_path):
        os.remove(file_path)
        print(f"Deleted file: {file_path}")
    
    # Update indices after deletion to maintain consistency
    # (In this implementation, we just need to make sure names_db and embeddings_db stay in sync)
    
    return True, f"Image at index {index} deleted successfully"


def resync_embeddings():
    """Reload embeddings from the image folder to keep everything in sync"""
    global embeddings_db, image_names_db
    
    # Create a new dataset to get current images
    dataset_root = './images'
    current_dataset = ImageDataset(root_dir=dataset_root, transform=transform)
    print(f"Found {len(current_dataset)} images in {dataset_root}")
    current_dataloader = DataLoader(current_dataset, batch_size=1, shuffle=False, num_workers=1)

    embeddings_db = []
    image_names_db = []
    
    with torch.no_grad():
        for i, (img, person_name) in enumerate(current_dataloader):
            if i >= 20:  # demo limit
                break
            img = img.to(device)
            emb = model.get_embeddings(img)
            embeddings_db.append(emb)
            image_names_db.append(person_name)

    print(f"Resynced {len(embeddings_db)} embeddings and names.")

@app.route('/')
def index():
    # Pass the image names for editing
    return render_template('index.html', image_names=image_names_db)

@app.route('/upload', methods=['POST'])
def upload_image():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    try:
        # Load and preprocess the image
        img = Image.open(file.stream).convert('RGB')
        original_img = img.copy()  # Keep original for display
        
        # Save the uploaded image permanently
        saved_name = save_uploaded_image(img, file.filename)
        
        img_tensor = transform(img).unsqueeze(0).to(device)
        
        # Get embedding for the uploaded image
        with torch.no_grad():
            uploaded_embedding = model.get_embeddings(img_tensor)
        
        # Find most similar image in the database
        if embeddings_db:
            distances = model.distance_to_embeddings(uploaded_embedding, embeddings_db)
            
            # Find the index of the minimum distance
            min_idx = distances.index(min(distances))  # Find index of minimum distance
            min_distance = distances[min_idx]
        else:
            min_idx = -1
            min_distance = float('inf')
        
        # Convert image to base64 for display in the frontend
        img_buffer = BytesIO()
        original_img.save(img_buffer, format='PNG')
        img_str = base64.b64encode(img_buffer.getvalue()).decode()
        
        if min_idx != -1 and min_distance is not None:
            result_text = f"Most similar face found at index {min_idx} with distance {min_distance:.4f}"
        else:
            result_text = "No similar face found in the database"
            
        return jsonify({
            'success': True,
            'image': img_str,
            'similarity': min_distance if min_idx != -1 and min_distance != float('inf') else None,
            'result': result_text,
            'index': min_idx,
            'saved_name': saved_name
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/update_name', methods=['POST'])
def update_name():
    """Update the name for a specific index"""
    try:
        data = request.json
        index = int(data.get('index', -1))
        new_name = data.get('name', '')
        
        if index < 0 or index >= len(image_names_db):
            return jsonify({'error': 'Invalid index'}), 400
        
        # Update the name in the database
        old_name = image_names_db[index]
        image_names_db[index] = new_name
        
        # Rename the actual file if needed
        old_path = os.path.join('./images', old_name)
        new_path = os.path.join('./images', new_name)
        
        if os.path.exists(old_path):
            # Ensure the new name has the correct extension
            old_ext = os.path.splitext(old_name)[1]
            if not new_name.lower().endswith(old_ext.lower()):
                new_name = new_name + old_ext
                new_path = os.path.join('./images', new_name)
                image_names_db[index] = new_name
            
            os.rename(old_path, new_path)
        
        return jsonify({
            'success': True,
            'message': f'Name updated for index {index}',
            'new_name': new_name
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/delete_image', methods=['POST'])
def delete_image():
    """Delete an image by its index"""
    try:
        data = request.json
        index = int(data.get('index', -1))
        
        if index < 0 or index >= len(image_names_db):
            return jsonify({'error': 'Invalid index'}), 400
        
        success, message = delete_image_by_index(index)
        
        if success:
            return jsonify({
                'success': True,
                'message': message,
                'deleted_index': index
            })
        else:
            return jsonify({'error': message}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/recognize', methods=['POST'])
def recognize_image():
    """Recognize a face from an uploaded image without saving it"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    try:
        # Load and preprocess the image
        img = Image.open(file.stream).convert('RGB')
        original_img = img.copy()  # Keep original for display
        
        img_tensor = transform(img).unsqueeze(0).to(device)
        
        # Get embedding for the uploaded image
        with torch.no_grad():
            uploaded_embedding = model.get_embeddings(img_tensor)
        
        # Find most similar image in the database
        if embeddings_db:
            distances = model.distance_to_embeddings(uploaded_embedding, embeddings_db)
            
            # Find the index of the minimum distance
            min_idx = distances.index(min(distances))  # Find index of minimum distance
            min_distance = distances[min_idx]
        else:
            min_idx = -1
            min_distance = float('inf')
        
        # Convert image to base64 for display in the frontend
        img_buffer = BytesIO()
        original_img.save(img_buffer, format='PNG')
        img_str = base64.b64encode(img_buffer.getvalue()).decode()
        
        if min_idx != -1 and min_distance is not None:
            result_text = f"Most similar face found at index {min_idx} with distance {min_distance:.4f} with name {image_names_db[min_idx]}"
        else:
            result_text = "No similar face found in the database"
            
        return jsonify({
            'success': True,
            'image': img_str,
            'similarity': min_distance if min_idx != -1 and min_distance != float('inf') else None,
            'result': result_text,
            'index': min_idx,
            'name': image_names_db[min_idx]
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/image_names')
def get_image_names():
    """Return current image names for UI display"""
    return jsonify({'image_names': image_names_db})


@app.route('/count_faces_in_room', methods=['POST'])
def count_faces_in_room():
    """Count faces in a room image and recognize them"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    # Get optional threshold parameter from request
    threshold = float(request.form.get('threshold', 20.0))  # Default threshold of 20.0
    
    try:
        # Load and preprocess the image
        img = Image.open(file.stream).convert('RGB')
        original_img = img.copy()
        
        # Detect faces in the image
        faces = detect_faces_in_image(img)
        face_count = len(faces)
        
        # Prepare results for each detected face
        recognized_faces = []
        
        for i, face_data in enumerate(faces):
            # Extract face from bounding box
            face_img = extract_face_from_bbox(img, face_data)
            
            # Preprocess for the VAE model
            face_tensor = transform(face_img).unsqueeze(0).to(device)
            
            # Get embedding for the face
            with torch.no_grad():
                face_embedding = model.get_embeddings(face_tensor)
            
            # Find most similar face in the database
            if embeddings_db:
                distances = model.distance_to_embeddings(face_embedding, embeddings_db)
                
                # Find the index of the minimum distance
                min_idx = distances.index(min(distances))
                min_distance = distances[min_idx]
                
                if min_distance < threshold:
                    recognized_person = {
                        'index': min_idx,
                        'name': image_names_db[min_idx],
                        'distance': min_distance,
                        'bbox': face_data['box'],
                        'confidence': 1.0 - (min_distance / threshold)  # Normalize confidence
                    }
                else:
                    recognized_person = {
                        'index': -1,
                        'name': 'Unknown',
                        'distance': min_distance,
                        'bbox': face_data['box'],
                        'confidence': 0.0
                    }
            else:
                recognized_person = {
                    'index': -1,
                    'name': 'Unknown',
                    'distance': float('inf'),
                    'bbox': face_data['box'],
                    'confidence': 0.0
                }
            
            recognized_faces.append(recognized_person)
        
        # Convert image to base64 for display
        img_buffer = BytesIO()
        original_img.save(img_buffer, format='PNG')
        img_str = base64.b64encode(img_buffer.getvalue()).decode()
        
        return jsonify({
            'success': True,
            'image': img_str,
            'face_count': face_count,
            'recognized_faces': recognized_faces,
            'message': f'Found {face_count} faces in the room. {len([f for f in recognized_faces if f["name"] != "Unknown"])} recognized, {len([f for f in recognized_faces if f["name"] == "Unknown"])} unknown.',
            'threshold': threshold
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Load the model when the application starts
    print("Loading model...")
    if load_model():
        print("Loading embeddings...")
        load_embeddings()
        print("Starting Flask server on http://localhost:5000")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("Failed to load model. Please ensure you have trained the model and saved the checkpoint.")
        print("The model checkpoint should be at './facial-recognition/checkpoints/checkpoint_epoch_10.pth'")
