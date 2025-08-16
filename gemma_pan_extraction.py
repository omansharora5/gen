# PAN Extraction Pipeline using google/gemma-3n-E2B-it
# Complete solution for extracting PAN-Person relationships from PDF documents

import subprocess
import sys
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

def install_requirements():
    """Install required packages for Gemma model"""
    packages = [
        "torch",
        "transformers>=4.42.0",
        "accelerate",
        "PyMuPDF",
        "pandas"
    ]
    
    print("Installing requirements for google/gemma-3n-E2B-it...")
    for package in packages:
        try:
            print(f"Installing {package}...")
            subprocess.run([sys.executable, "-m", "pip", "install", package, "--quiet"], 
                          check=True)
        except subprocess.CalledProcessError as e:
            print(f"Failed to install {package}: {e}")
    
    print("✅ All packages installed successfully!")
    print("🔄 Please RESTART RUNTIME and run the script again!")
    return True

# Try to import required modules, install if missing
try:
    import fitz  # PyMuPDF
    import pandas as pd
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import json
    import os
    import re
except ImportError:
    print("Missing required packages. Installing...")
    install_requirements()
    import os
    os.kill(os.getpid(), 9)  # Force restart

def find_pdf_file():
    """Automatically find PDF file in current directory"""
    pdf_files = [f for f in os.listdir('.') if f.lower().endswith('.pdf') or 'pdf' in f.lower()]
    
    if not pdf_files:
        print("❌ No PDF file found in current directory!")
        print("Please upload a PDF file and run again.")
        return None
    
    pdf_path = pdf_files[0]
    print(f"✅ Found PDF: {pdf_path}")
    return pdf_path

def extract_text_from_pdf(pdf_path):
    """Extract text from all pages of PDF"""
    print(f"📄 Opening PDF: {pdf_path}")
    
    try:
        doc = fitz.open(pdf_path)
        page_texts = []
        
        print(f"📊 PDF has {len(doc)} pages")
        
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            text = page.get_text()
            page_texts.append(text)
            print(f"  ✓ Extracted text from page {page_num + 1}")
        
        doc.close()
        print(f"✅ Successfully extracted text from {len(page_texts)} pages")
        return page_texts
        
    except Exception as e:
        print(f"❌ Error reading PDF: {e}")
        raise

def initialize_gemma_model():
    """Initialize the Gemma model and tokenizer"""
    model_name = "google/gemma-3n-E2B-it"
    print(f"🤖 Loading model: {model_name}")
    
    try:
        # Load tokenizer
        print("  Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Add padding token if missing
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # Load model
        print("  Loading model...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True
        )
        
        print(f"✅ Model loaded successfully on device: {model.device}")
        return tokenizer, model
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        print("\n🔧 Possible solutions:")
        print("1. Check if model name is correct: google/gemma-3n-E2B-it")
        print("2. Try updating transformers: pip install transformers --upgrade")
        print("3. Check internet connection")
        raise

def create_pan_extraction_prompt(page_text):
    """Create optimized prompt for PAN extraction"""
    prompt = f"""You are an expert financial document analyst. Extract PAN-Person relationships from the following text.

TASK: Identify all Permanent Account Numbers (PANs) and the persons they belong to.

EXTRACTION RULES:
- PAN format: Exactly 10 characters (5 letters + 4 digits + 1 letter) e.g., AAUFM6247N
- Look for direct relationships: "Mr. John's PAN is XXXXX", "PAN XXXXX belongs to Ms. Jane"
- Extract from any format: tables, paragraphs, lists, forms
- Include titles: Mr., Ms., Dr., etc. in person names

OUTPUT FORMAT: Provide ONLY a JSON response in this exact format:
{{"relations": [{{"subject": "PAN_CODE", "relation": "PAN_Of", "object": "Person_Name"}}]}}

If no PAN relationships are found, return: {{"relations": []}}

DOCUMENT TEXT:
{page_text[:1500]}

JSON OUTPUT:"""
    
    return prompt

def extract_relations_from_page(tokenizer, model, page_text, page_num):
    """Extract PAN relationships from a single page"""
    print(f"🔍 Processing page {page_num + 1}...")
    
    if not page_text.strip():
        print(f"  ⚠️ Page {page_num + 1} is empty, skipping...")
        return []
    
    try:
        # Create prompt
        prompt = create_pan_extraction_prompt(page_text)
        
        # Tokenize input
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048, padding=True)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        
        # Generate response
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=400,
                temperature=0.1,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        
        # Decode response (only new tokens)
        input_length = inputs['input_ids'].shape[1]
        new_tokens = outputs[0][input_length:]
        response = tokenizer.decode(new_tokens, skip_special_tokens=True)
        
        # Extract JSON from response
        json_start = response.find("{")
        if json_start == -1:
            print(f"  ⚠️ No JSON found in response for page {page_num + 1}")
            return []
        
        json_end = response.rfind("}") + 1
        json_text = response[json_start:json_end]
        
        try:
            result = json.loads(json_text)
            relations = result.get("relations", [])
            print(f"  ✅ Found {len(relations)} relations on page {page_num + 1}")
            
            # Show sample for debugging
            if relations:
                sample = relations[0]
                print(f"    Sample: {sample['subject']} → {sample['object']}")
            
            return relations
            
        except json.JSONDecodeError as e:
            print(f"  ❌ JSON parse error on page {page_num + 1}: {e}")
            print(f"    Raw response: {response[:200]}...")
            return []
            
    except Exception as e:
        print(f"  ❌ Error processing page {page_num + 1}: {e}")
        return []

def validate_pan_format(pan):
    """Validate PAN format using regex"""
    pan_pattern = r"^[A-Z]{5}[0-9]{4}[A-Z]{1}$"
    return bool(re.match(pan_pattern, pan))

def clean_and_validate_relations(all_relations):
    """Clean, validate and deduplicate extracted relations"""
    print(f"\n🧹 Cleaning and validating {len(all_relations)} extracted relations...")
    
    cleaned_relations = []
    seen_relations = set()
    validation_stats = {
        "total_input": len(all_relations),
        "valid_pan_format": 0,
        "invalid_pan_format": 0,
        "duplicates_removed": 0,
        "final_count": 0
    }
    
    for rel in all_relations:
        # Extract fields
        subject = rel.get("subject", "").strip().upper()
        relation = rel.get("relation", "").strip()
        obj = rel.get("object", "").strip()
        
        # Skip empty relations
        if not all([subject, relation, obj]):
            continue
        
        # Validate PAN format
        if not validate_pan_format(subject):
            validation_stats["invalid_pan_format"] += 1
            print(f"  ⚠️ Invalid PAN format: {subject}")
            continue
        
        validation_stats["valid_pan_format"] += 1
        
        # Check for duplicates
        unique_key = f"{subject}|{obj}"
        if unique_key in seen_relations:
            validation_stats["duplicates_removed"] += 1
            continue
        
        seen_relations.add(unique_key)
        
        # Add cleaned relation
        cleaned_relations.append({
            "Subject": subject,
            "Relation": "PAN_Of",
            "Object": obj.title()
        })
    
    validation_stats["final_count"] = len(cleaned_relations)
    
    # Print validation summary
    print(f"📊 Validation Results:")
    print(f"  • Total input relations: {validation_stats['total_input']}")
    print(f"  • Valid PAN format: {validation_stats['valid_pan_format']}")
    print(f"  • Invalid PAN format: {validation_stats['invalid_pan_format']}")
    print(f"  • Duplicates removed: {validation_stats['duplicates_removed']}")
    print(f"  • Final clean relations: {validation_stats['final_count']}")
    
    return cleaned_relations, validation_stats

def save_results_to_csv(cleaned_relations, validation_stats, pdf_path):
    """Save results to CSV and create validation report"""
    output_csv = "extraction_results.csv"
    
    if cleaned_relations:
        # Create DataFrame
        df = pd.DataFrame(cleaned_relations)
        df = df.sort_values('Subject')
        
        # Save to CSV
        df.to_csv(output_csv, index=False)
        
        print(f"\n✅ Successfully saved {len(df)} unique relations to {output_csv}")
        print("\n📋 Extracted PAN-Person Relationships:")
        print("=" * 50)
        print(df.to_string(index=False))
        
        # Create validation report
        report_path = "pan_extraction_report.txt"
        with open(report_path, 'w') as f:
            f.write("PAN Extraction Validation Report\n")
            f.write("=" * 40 + "\n\n")
            f.write(f"Source PDF: {pdf_path}\n")
            f.write(f"Model used: google/gemma-3n-E2B-it\n")
            f.write(f"Processing date: {pd.Timestamp.now()}\n\n")
            f.write("Validation Statistics:\n")
            f.write(f"  Total input relations: {validation_stats['total_input']}\n")
            f.write(f"  Valid PAN format: {validation_stats['valid_pan_format']}\n")
            f.write(f"  Invalid PAN format: {validation_stats['invalid_pan_format']}\n")
            f.write(f"  Duplicates removed: {validation_stats['duplicates_removed']}\n")
            f.write(f"  Final clean relations: {validation_stats['final_count']}\n\n")
            f.write("Extracted Relationships:\n")
            f.write(df.to_string(index=False))
        
        print(f"📄 Validation report saved to: {report_path}")
        
        # Download files in Colab
        try:
            from google.colab import files
            files.download(output_csv)
            files.download(report_path)
            print("📥 Files downloaded successfully!")
        except ImportError:
            print("💡 Files saved locally (not in Colab environment)")
        
    else:
        # Create empty CSV
        df = pd.DataFrame(columns=['Subject', 'Relation', 'Object'])
        df.to_csv(output_csv, index=False)
        print(f"\n⚠️ No valid PAN relationships found. Created empty CSV: {output_csv}")
        
        try:
            from google.colab import files
            files.download(output_csv)
        except ImportError:
            pass

def main():
    """Main execution function"""
    print("=" * 60)
    print("🔍 PAN ENTITY EXTRACTION PIPELINE")
    print("📱 Model: google/gemma-3n-E2B-it")
    print("=" * 60)
    
    try:
        # Step 1: Find PDF file
        pdf_path = find_pdf_file()
        if not pdf_path:
            return
        
        # Step 2: Extract text from PDF
        page_texts = extract_text_from_pdf(pdf_path)
        
        # Step 3: Initialize Gemma model
        tokenizer, model = initialize_gemma_model()
        
        # Step 4: Process each page
        print(f"\n🔄 Processing {len(page_texts)} pages...")
        all_relations = []
        
        for page_num, page_text in enumerate(page_texts):
            relations = extract_relations_from_page(tokenizer, model, page_text, page_num)
            all_relations.extend(relations)
        
        # Step 5: Clean and validate results
        cleaned_relations, validation_stats = clean_and_validate_relations(all_relations)
        
        # Step 6: Save results
        save_results_to_csv(cleaned_relations, validation_stats, pdf_path)
        
        print(f"\n🎉 Pipeline completed successfully!")
        print(f"📊 Processed {len(page_texts)} pages from {pdf_path}")
        print(f"✅ Final output: {validation_stats['final_count']} PAN-Person relationships")
        
    except Exception as e:
        print(f"\n❌ Pipeline failed with error: {e}")
        print("\n🔧 Troubleshooting tips:")
        print("1. Ensure PDF file is uploaded")
        print("2. Check internet connection for model download")
        print("3. Restart runtime if needed")
        raise

if __name__ == "__main__":
    main()