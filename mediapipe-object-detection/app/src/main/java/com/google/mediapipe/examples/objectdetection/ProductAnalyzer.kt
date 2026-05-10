package com.google.mediapipe.examples.objectdetection

class ProductAnalyzer {
    fun generateReport(results: List<DetectionResult>): String {
        if (results.isEmpty()) return "Продукты не распознаны"

        val report = StringBuilder("В ХОЛОДИЛЬНИКЕ:\n\n")

        results.forEach { item ->
            val russianName = when(item.label) {
                "bottle" -> "Напиток/Молоко"
                "orange" -> "Апельсин/Помидор"
                "apple" -> "Яблоко/Овощ"
                "broccoli" -> "Брокколи"
                "carrot" -> "Морковь"
                "sandwich" -> "Бутерброд"
                "bowl" -> "Контейнер/Миска"
                else -> item.label
            }
            report.append("- $russianName\n")
        }
        return report.toString()
    }
}
