import sys
import os

# Set PySpark environment variables to use the current python executable
os.environ['PYSPARK_PYTHON'] = sys.executable
os.environ['PYSPARK_DRIVER_PYTHON'] = sys.executable

# Set JAVA_HOME to the detected Java 8 installation
os.environ['JAVA_HOME'] = r"C:\Program Files\BellSoft\LibericaJDK-8-Full"

# Set HADOOP_HOME for Spark on Windows
os.environ['HADOOP_HOME'] = r"d:\ihat\hadoop"

# Add hadoop bin to PATH
hadoop_bin = os.path.join(os.environ['HADOOP_HOME'], 'bin')
if hadoop_bin not in os.environ['PATH']:
    os.environ['PATH'] += os.pathsep + hadoop_bin


import sparknlp
from sparknlp.pretrained import PretrainedPipeline

class NEREngine:
    def __init__(self, mock=False):
        self.mock = mock
        if self.mock:
            print("NER Engine initialized in MOCK MODE. No model loaded.", flush=True)
            return

        print("Initializing Spark NLP...", flush=True)
        self.spark = sparknlp.start()
        print("Spark NLP initialized.", flush=True)
        
        # recognize_entities_dl is a standard pipeline that includes:
        # DocumentAssembler, SentenceDetector, Tokenizer, Embeddings, NerDLModel, NerConverter
        print("Loading pretrained pipeline 'recognize_entities_dl'...", flush=True)
        self.pipeline = PretrainedPipeline("recognize_entities_dl", lang="en")
        print("Pipeline loaded.", flush=True)

    def extract_entities(self, text):
        if self.mock:
            print("[MOCK] Extracting entities...", flush=True)
            return [
                {"text": "John Doe", "label": "PER", "confidence": 0.99},
                {"text": "2023-10-27", "label": "DATE", "confidence": 0.98},
                {"text": "General Hospital", "label": "ORG", "confidence": 0.95}
            ]

        result = self.pipeline.fullAnnotate(text)[0]
        
        entities = []
        for chunk in result['entities']:
            entities.append({
                "text": chunk.result,
                "label": chunk.metadata['entity'],
                "confidence": chunk.metadata.get('confidence', 'N/A')
            })
        return entities

if __name__ == "__main__":
    # Test
    # ner = NEREngine()
    # print(ner.extract_entities("John Doe visited the clinic on 2023-10-10."))
    pass
