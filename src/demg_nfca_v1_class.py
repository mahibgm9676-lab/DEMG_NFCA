import os
import numpy as np
import pandas as pd

class DEMGNFCA:
    """
    Dynamic Entropy-Guided Multi-Granular Neutrosophic Formal Concept Analysis (DEMG-NFCA)
    Processes Single-Valued Neutrosophic Contexts K = (G, M, R~) where R~(g, m) = (T, I, F)
    """
    def __init__(self, objects, attributes, context_data):
        """
        :param objects: list of object labels [h1, h2, ...]
        :param attributes: list of attribute labels [o1, o2, ...]
        :param context_data: dict or 3D numpy array of shape (len(objects), len(attributes), 3)
                             representing (T, I, F) triples
        """
        self.objects = objects
        self.attributes = attributes
        self.raw_data = np.array(context_data, dtype=float)
        self.num_objects = len(objects)
        self.num_attributes = len(attributes)

    def compute_neutrosophic_entropy(self):
        """
        Computes attribute-level neutrosophic information entropy E(m):
        E(m) = 1 - (1/|G|) * sum_{g in G} (|T(g,m) - F(g,m)| + |I(g,m) - 0.5|)
        Returns dictionary of attribute -> entropy value.
        """
        entropies = {}
        for j, attr in enumerate(self.attributes):
            T = self.raw_data[:, j, 0]
            I = self.raw_data[:, j, 1]
            F = self.raw_data[:, j, 2]
            
            # Information clarity term
            clarity = np.abs(T - F) + np.abs(I - 0.5)
            entropy = 1.0 - (1.0 / self.num_objects) * np.sum(clarity)
            entropies[attr] = float(np.clip(entropy, 0.0, 1.0))
        return entropies

    def get_optimal_thresholds(self):
        """
        Determines entropy-guided dynamic thresholds alpha*, beta*, gamma*
        based on overall mean T, I, F distributions.
        """
        alpha_star = float(np.mean(self.raw_data[:, :, 0]))
        beta_star = float(np.mean(self.raw_data[:, :, 1]))
        gamma_star = float(np.mean(self.raw_data[:, :, 2]))
        return alpha_star, beta_star, gamma_star

    def reduce_attributes(self, max_entropy_threshold=0.8):
        """
        Filters out redundant or highly indeterminate attributes whose entropy exceeds the cutoff.
        """
        entropies = self.compute_neutrosophic_entropy()
        selected_attrs = [attr for attr, e in entropies.items() if e <= max_entropy_threshold]
        selected_indices = [self.attributes.index(attr) for attr in selected_attrs]
        
        reduced_raw = self.raw_data[:, selected_indices, :]
        return DEMGNFCA(self.objects, selected_attrs, reduced_raw), entropies

    def conceptual_binary_scaling(self, alpha=0.5, beta=0.3, gamma=0.3):
        """
        Scales single-valued neutrosophic context K to binary context K* = (G, M, I*):
        I*(g, m) = 1 IF T(g,m) >= alpha AND I(g,m) <= beta AND F(g,m) <= gamma
                   0 OTHERWISE
        """
        T = self.raw_data[:, :, 0]
        I = self.raw_data[:, :, 1]
        F = self.raw_data[:, :, 2]
        
        binary_matrix = (T >= alpha) & (I <= beta) & (F <= gamma)
        return binary_matrix.astype(int)

    def export_to_cxt(self, output_path, alpha=0.5, beta=0.3, gamma=0.3):
        """
        Exports scaled binary formal context to Burmeister (.cxt) format for ConExp (Concept Explorer).
        """
        binary_matrix = self.conceptual_binary_scaling(alpha, beta, gamma)
        
        lines = ["B", "", str(self.num_objects), str(self.num_attributes), ""]
        # Add Object Names
        for obj in self.objects:
            lines.append(str(obj))
        # Add Attribute Names
        for attr in self.attributes:
            lines.append(str(attr))
        # Add Binary Matrix
        for i in range(self.num_objects):
            row_str = "".join(["X" if binary_matrix[i, j] == 1 else "." for j in range(self.num_attributes)])
            lines.append(row_str)
            
        cxt_content = "\n".join(lines) + "\n"
        
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(cxt_content)
        
        return cxt_content

    @staticmethod
    def calculate_concept_drift(matrix_t1, matrix_t2):
        """
        Calculates Temporal Concept Drift Index (CDI) between time t1 and t2:
        CDI = 1 - (|Extent_t1 cap Extent_t2|) / (|Extent_t1 cup Extent_t2|)
        """
        intersection = np.logical_and(matrix_t1, matrix_t2).sum()
        union = np.logical_or(matrix_t1, matrix_t2).sum()
        if union == 0:
            return 0.0
        jaccard_sim = intersection / union
        return float(1.0 - jaccard_sim)


if __name__ == "__main__":
    # Sample Dataset from Paper Table 2
    objects = ["h1", "h2", "h3", "h4", "h5", "h6"]
    attributes = ["o1", "o2", "o3"]
    
    # Context at time t1
    data_t1 = [
        [[1.0, 0.2, 0.3], [0.9, 0.1, 0.3], [0.1, 0.7, 0.3]],  # h1
        [[0.9, 0.1, 0.1], [0.9, 0.9, 0.9], [0.1, 0.2, 0.9]],  # h2
        [[0.1, 0.2, 0.9], [0.1, 0.6, 0.2], [0.2, 0.3, 0.8]],  # h3
        [[0.6, 0.0, 0.1], [0.1, 0.1, 0.9], [0.1, 0.3, 0.9]],  # h4
        [[0.9, 0.1, 0.2], [0.1, 0.9, 0.1], [0.1, 0.1, 0.9]],  # h5
        [[0.0, 0.0, 1.0], [0.9, 0.1, 0.1], [0.2, 0.1, 0.9]]   # h6
    ]

    # Context at time t2 (Simulated slight evolution for drift measurement)
    data_t2 = [
        [[0.9, 0.2, 0.3], [0.9, 0.1, 0.3], [0.2, 0.6, 0.3]],  # h1
        [[0.9, 0.1, 0.1], [0.8, 0.8, 0.8], [0.1, 0.2, 0.9]],  # h2
        [[0.1, 0.2, 0.9], [0.2, 0.5, 0.2], [0.2, 0.3, 0.8]],  # h3
        [[0.7, 0.0, 0.1], [0.1, 0.1, 0.9], [0.1, 0.3, 0.9]],  # h4
        [[0.9, 0.1, 0.2], [0.2, 0.8, 0.1], [0.1, 0.1, 0.9]],  # h5
        [[0.1, 0.0, 0.9], [0.9, 0.1, 0.1], [0.2, 0.1, 0.9]]   # h6
    ]

    # Instantiate model
    model_t1 = DEMGNFCA(objects, attributes, data_t1)
    model_t2 = DEMGNFCA(objects, attributes, data_t2)

    # Step 1: Entropy Computation
    entropies = model_t1.compute_neutrosophic_entropy()
    print("Neutrosophic Information Entropies:", entropies)

    # Step 2: Optimal Dynamic Thresholds
    alpha_s, beta_s, gamma_s = model_t1.get_optimal_thresholds()
    print(f"Optimal Entropy-Guided Thresholds: alpha*={alpha_s:.3f}, beta*={beta_s:.3f}, gamma*={gamma_s:.3f}")

    # Step 3: Conceptual Binary Scaling
    binary_t1 = model_t1.conceptual_binary_scaling(alpha=0.5, beta=0.3, gamma=0.3)
    binary_t2 = model_t2.conceptual_binary_scaling(alpha=0.5, beta=0.3, gamma=0.3)
    print("\nScaled Binary Context Matrix (t1):\n", binary_t1)

    # Step 4: Export to ConExp (.cxt) format
    cxt_path = "/workspace/scratch/demg_nfca/neutrosophic_scaled.cxt"
    cxt_str = model_t1.export_to_cxt(cxt_path, alpha=0.5, beta=0.3, gamma=0.3)
    print("\nGenerated Burmeister CXT File:\n", cxt_str)

    # Step 5: Calculate Temporal Concept Drift Index
    cdi = DEMGNFCA.calculate_concept_drift(binary_t1, binary_t2)
    print(f"Concept Drift Index (CDI) between t1 and t2: {cdi:.4f}")
