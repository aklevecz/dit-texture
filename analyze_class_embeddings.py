"""
Analyze class embedding distances to find which textures are close in latent space
"""

import torch
import numpy as np
from dit_texture import DiT_Texture

TEXTURE_CATEGORIES = [
    'banded', 'blotchy', 'braided', 'bubbly', 'bumpy', 'chequered',
    'cobwebbed', 'cracked', 'crosshatched', 'crystalline', 'dotted',
    'fibrous', 'flecked', 'freckled', 'frilly', 'gauzy', 'grid',
    'grooved', 'honeycombed', 'interlaced', 'knitted', 'lacelike',
    'lined', 'marbled', 'matted', 'meshed', 'paisley', 'perforated',
    'pitted', 'pleated', 'polka-dotted', 'porous', 'potholed',
    'scaly', 'smeared', 'spiralled', 'sprinkled', 'stained',
    'stratified', 'striped', 'studded', 'swirly', 'veined',
    'waffled', 'woven', 'wrinkled', 'zigzagged'
]


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Analyze class embedding distances')
    parser.add_argument('--checkpoint', default='checkpoints/dit_texture_128_checkpoint_1.pt')
    parser.add_argument('--texture', type=str, default=None, help='Find nearest neighbors to this texture')
    parser.add_argument('--top_k', type=int, default=10, help='Show top K nearest neighbors')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load model
    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = checkpoint.get('config', {})

    model = DiT_Texture(
        img_size=config.get('img_size', 128),
        patch_size=config.get('patch_size', 8),
        in_channels=3,
        hidden_size=config.get('hidden_size', 384),
        depth=config.get('depth', 8),
        num_heads=config.get('num_heads', 6),
        mlp_ratio=4.0,
        num_classes=config.get('num_classes', 47)
    ).to(device)

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print("="*60)
    print("Class Embedding Analysis")
    print("="*60)

    # Get all class embeddings
    all_indices = torch.arange(len(TEXTURE_CATEGORIES), device=device)
    with torch.no_grad():
        all_embeddings = model.y_embedder(all_indices)  # [47, hidden_size]

    print(f"\nEmbedding dimension: {all_embeddings.shape[1]}")

    if args.texture:
        # Find nearest neighbors to specific texture
        texture_idx = TEXTURE_CATEGORIES.index(args.texture)
        texture_emb = all_embeddings[texture_idx:texture_idx+1]  # [1, hidden_size]

        # Compute distances (L2)
        distances = torch.norm(all_embeddings - texture_emb, dim=1)  # [47]

        # Sort by distance
        sorted_indices = torch.argsort(distances)

        print(f"\nNearest neighbors to '{args.texture}':")
        print(f"{'Rank':<6} {'Texture':<20} {'Distance':<12} {'Cosine Sim':<12}")
        print("-" * 60)

        for rank, idx in enumerate(sorted_indices[:args.top_k]):
            idx = idx.item()
            dist = distances[idx].item()

            # Also compute cosine similarity
            cos_sim = torch.nn.functional.cosine_similarity(
                texture_emb, all_embeddings[idx:idx+1], dim=1
            ).item()

            marker = "*" if idx == texture_idx else " "
            print(f"{marker} {rank+1:<4} {TEXTURE_CATEGORIES[idx]:<20} {dist:<12.4f} {cos_sim:<12.4f}")

        print("\n" + "="*60)
        print("Good morphing candidates (closest neighbors):")
        print("="*60)
        for rank, idx in enumerate(sorted_indices[1:6]):  # Skip self, show next 5
            idx = idx.item()
            dist = distances[idx].item()
            print(f"{rank+1}. {TEXTURE_CATEGORIES[idx]} (distance: {dist:.4f})")

    else:
        # Show global statistics
        # Compute pairwise distance matrix
        print("\nComputing pairwise distances...")
        distance_matrix = torch.cdist(all_embeddings, all_embeddings, p=2)  # [47, 47]

        # Find closest pairs (excluding self-pairs)
        distance_matrix_np = distance_matrix.cpu().numpy()
        np.fill_diagonal(distance_matrix_np, np.inf)  # Ignore self-pairs

        print("\nTop 20 closest texture pairs in embedding space:")
        print(f"{'Rank':<6} {'Texture 1':<20} {'Texture 2':<20} {'Distance':<12}")
        print("-" * 70)

        # Find all pairs and sort
        pairs = []
        for i in range(len(TEXTURE_CATEGORIES)):
            for j in range(i+1, len(TEXTURE_CATEGORIES)):
                pairs.append((i, j, distance_matrix_np[i, j]))

        pairs.sort(key=lambda x: x[2])

        for rank, (i, j, dist) in enumerate(pairs[:20]):
            print(f"{rank+1:<6} {TEXTURE_CATEGORIES[i]:<20} {TEXTURE_CATEGORIES[j]:<20} {dist:<12.4f}")

        print("\n" + "="*60)
        print("These pairs should morph smoothly!")
        print("Try: python simple_working_interpolation.py --texture1 <tex1> --texture2 <tex2>")
        print("="*60)


if __name__ == '__main__':
    main()
