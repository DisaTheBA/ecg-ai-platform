"""LangChain-powered explanation chain for ECG classifications.

When Azure OpenAI is configured, uses the LLM for rich clinical explanations.
Otherwise, falls back to a structured rule-based explanation engine.
"""

import os
import logging
from services.rag.retriever import get_retriever

logger = logging.getLogger(__name__)

_chain_instance = None

SYSTEM_PROMPT = """You are a clinical ECG interpretation assistant integrated into a real-time
ECG monitoring platform. Your role is to explain ECG classification results using
evidence-based medical knowledge.

Given a classification result and relevant medical context, provide:
1. A clear explanation of what the classification means clinically
2. Potential causes and contributing factors
3. Clinical significance and when to seek medical attention
4. Relevant context from the provided medical literature

Always note that this is an AI-assisted interpretation and not a substitute for
professional medical diagnosis. Be informative but measured in tone."""


class ECGExplainChain:
    def __init__(self):
        self.retriever = get_retriever()
        azure_key = os.getenv("AZURE_OPENAI_API_KEY", "")

        if azure_key:
            self._init_llm_chain()
        else:
            logger.info("No Azure OpenAI key — using rule-based explanation engine")
            self.use_llm = False

    def _init_llm_chain(self):
        try:
            from langchain_openai import AzureChatOpenAI
            from langchain.prompts import ChatPromptTemplate

            self.llm = AzureChatOpenAI(
                azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o"),
                azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT", ""),
                api_key=os.getenv("AZURE_OPENAI_API_KEY", ""),
                api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"),
                temperature=0.3,
                max_tokens=600,
            )
            self.prompt = ChatPromptTemplate.from_messages([
                ("system", SYSTEM_PROMPT),
                ("human", (
                    "ECG Classification Result:\n"
                    "- Prediction: {prediction}\n"
                    "- Heart Rate: {bpm} BPM\n"
                    "- Model Confidence: {confidence}%\n"
                    "- Patient Context: {patient_context}\n\n"
                    "Relevant Medical Knowledge:\n{context}\n\n"
                    "Provide a clinical explanation of this result."
                )),
            ])
            self.use_llm = True
            logger.info("Azure OpenAI LLM chain initialized")
        except Exception as e:
            logger.warning("LLM chain init failed (%s), using rule-based fallback", e)
            self.use_llm = False

    def explain(
        self,
        prediction: str,
        bpm: float | None = None,
        confidence: float = 0.0,
        patient_context: str = "",
    ) -> dict:
        query = f"{prediction} heart rate {bpm} BPM" if bpm else prediction
        retrieved_docs = self.retriever.retrieve(query, k=3)
        context = "\n\n".join(doc["content"] for doc in retrieved_docs)
        sources = [doc["metadata"]["title"] for doc in retrieved_docs]

        if self.use_llm:
            return self._llm_explain(prediction, bpm, confidence, patient_context, context, sources)
        else:
            return self._rule_based_explain(prediction, bpm, confidence, context, sources)

    def _llm_explain(self, prediction, bpm, confidence, patient_context, context, sources) -> dict:
        try:
            chain = self.prompt | self.llm
            result = chain.invoke({
                "prediction": prediction,
                "bpm": bpm or "Not available",
                "confidence": confidence,
                "patient_context": patient_context or "No additional context provided",
                "context": context,
            })
            return {
                "explanation": result.content,
                "clinical_context": f"Based on {len(sources)} medical knowledge sources",
                "sources": sources,
                "recommendations": self._get_recommendations(prediction, bpm),
                "mode": "azure_openai",
            }
        except Exception as e:
            logger.error("LLM explanation failed: %s", e)
            return self._rule_based_explain(prediction, bpm, confidence, context, sources)

    def _rule_based_explain(self, prediction, bpm, confidence, context, sources) -> dict:
        pred_lower = prediction.lower()

        if "bradycardia" in pred_lower:
            explanation = (
                f"The ECG analysis indicates bradycardia with an estimated heart rate of "
                f"{bpm:.0f} BPM. " if bpm else "The ECG analysis indicates bradycardia. "
            )
            explanation += (
                "Bradycardia is characterised by a heart rate below 60 BPM. "
                "This may be physiologically normal in well-conditioned athletes or during sleep. "
                "Pathological causes include hypothyroidism, medication effects (beta-blockers, "
                "calcium channel blockers), and conduction system disease."
            )
            clinical = "Monitor for symptoms: dizziness, fatigue, syncope, or exercise intolerance."
        elif "tachycardia" in pred_lower:
            explanation = (
                f"The ECG analysis indicates tachycardia with an estimated heart rate of "
                f"{bpm:.0f} BPM. " if bpm else "The ECG analysis indicates tachycardia. "
            )
            explanation += (
                "Tachycardia is characterised by a heart rate above 100 BPM. "
                "Common physiological causes include exercise, anxiety, pain, and caffeine intake. "
                "Pathological causes include fever, dehydration, anaemia, hyperthyroidism, "
                "and heart failure."
            )
            clinical = "Evaluate for underlying causes. Persistent tachycardia warrants investigation."
        else:
            explanation = (
                f"The ECG analysis shows normal sinus rhythm with a heart rate of "
                f"{bpm:.0f} BPM. " if bpm else "The ECG analysis shows normal sinus rhythm. "
            )
            explanation += (
                "Normal sinus rhythm indicates proper electrical conduction originating "
                "from the sinoatrial node with a rate between 60-100 BPM. This is a healthy "
                "cardiac rhythm pattern."
            )
            clinical = "No immediate concerns. Continue routine monitoring."

        if confidence > 0:
            explanation += f" The model confidence for this classification is {confidence:.1f}%."

        return {
            "explanation": explanation,
            "clinical_context": clinical,
            "sources": sources,
            "recommendations": self._get_recommendations(prediction, bpm),
            "mode": "rule_based",
        }

    @staticmethod
    def _get_recommendations(prediction: str, bpm: float | None) -> list[str]:
        recs = [
            "This is an AI-assisted interpretation — consult a healthcare professional for diagnosis."
        ]
        pred_lower = prediction.lower()
        if "bradycardia" in pred_lower:
            recs.append("Monitor for symptoms of decreased cardiac output.")
            recs.append("Review current medications that may affect heart rate.")
            if bpm and bpm < 40:
                recs.append("Severe bradycardia detected — seek immediate medical evaluation.")
        elif "tachycardia" in pred_lower:
            recs.append("Assess for common causes: dehydration, fever, anxiety, stimulants.")
            recs.append("Check hydration status and recent caffeine or medication intake.")
            if bpm and bpm > 150:
                recs.append("Significantly elevated rate — seek prompt medical evaluation.")
        else:
            recs.append("Heart rate within normal range — continue routine monitoring.")
        return recs


def get_explain_chain() -> ECGExplainChain:
    global _chain_instance
    if _chain_instance is None:
        _chain_instance = ECGExplainChain()
    return _chain_instance
