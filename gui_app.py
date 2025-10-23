import tkinter as tk
from tkinter import filedialog, messagebox
import os
import sys

# Add scripts to path
project_root = os.path.dirname(os.path.abspath(__file__))
scripts_path = os.path.join(project_root, 'scripts')
if scripts_path not in sys.path:
    sys.path.append(scripts_path)

from test_image_utils import test_image

class CurrencyDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Fake Currency Detection")
        self.root.geometry("500x400")
        
        # Model path
        self.model_path = os.path.join(project_root, 'models', 'classifier.pkl')
        
        # Check if model exists
        if not os.path.exists(self.model_path):
            messagebox.showerror("Error", "Model file not found. Please run main.py first to train the model.")
            return
        
        self.setup_ui()
    
    def setup_ui(self):
        # Title
        title_label = tk.Label(self.root, text="Fake Currency Detection", 
                              font=("Arial", 16, "bold"))
        title_label.pack(pady=20)
        
        # Instructions
        instruction_label = tk.Label(self.root, 
                                   text="Click 'Select Image' to test a currency image",
                                   font=("Arial", 10))
        instruction_label.pack(pady=10)
        
        # Select image button
        select_btn = tk.Button(self.root, text="Select Image", 
                              command=self.select_image,
                              font=("Arial", 12),
                              bg="#4CAF50", fg="white",
                              padx=20, pady=10)
        select_btn.pack(pady=20)
        
        # Result frame
        self.result_frame = tk.Frame(self.root)
        self.result_frame.pack(pady=20, padx=20, fill="both", expand=True)
        
        # Result text
        self.result_text = tk.Text(self.result_frame, height=15, width=50,
                                  font=("Courier", 10), wrap=tk.WORD)
        self.result_text.pack(fill="both", expand=True)
        
        # Scrollbar
        scrollbar = tk.Scrollbar(self.result_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.result_text.config(yscrollcommand=scrollbar.set)
        scrollbar.config(command=self.result_text.yview)
    
    def select_image(self):
        file_path = filedialog.askopenfilename(
            title="Select Currency Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
        )
        
        if file_path:
            self.test_image(file_path)
    
    def test_image(self, image_path):
        # Clear previous results
        self.result_text.delete(1.0, tk.END)
        
        # Show image path
        self.result_text.insert(tk.END, f"Testing image: {os.path.basename(image_path)}\n")
        self.result_text.insert(tk.END, f"Full path: {image_path}\n")
        self.result_text.insert(tk.END, "=" * 50 + "\n\n")
        
        try:
            # Test the image
            prediction, confidence, class_name = test_image(self.model_path, image_path)
            
            if prediction is not None:
                # Display results
                self.result_text.insert(tk.END, f"Prediction: {class_name.upper()}\n")
                self.result_text.insert(tk.END, f"Confidence: {confidence:.3f}\n\n")
                
                # Color coding
                if class_name == "genuine":
                    self.result_text.insert(tk.END, "✅ This appears to be GENUINE currency\n")
                    self.result_text.tag_add("genuine", "end-2l", "end-1l")
                    self.result_text.tag_config("genuine", foreground="green", font=("Arial", 12, "bold"))
                else:
                    self.result_text.insert(tk.END, "⚠️  This appears to be FAKE currency\n")
                    self.result_text.tag_add("fake", "end-2l", "end-1l")
                    self.result_text.tag_config("fake", foreground="red", font=("Arial", 12, "bold"))
                
                self.result_text.insert(tk.END, f"\nConfidence level: {confidence*100:.1f}%")
                
                if confidence < 0.7:
                    self.result_text.insert(tk.END, "\n\n⚠️  Low confidence - consider manual verification")
            else:
                self.result_text.insert(tk.END, "❌ Error: Could not process the image")
                
        except Exception as e:
            self.result_text.insert(tk.END, f"❌ Error: {str(e)}")

def main():
    root = tk.Tk()
    app = CurrencyDetectionApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
