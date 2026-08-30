package edu.tamu.cscedrl.visualizer;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.kafka.core.KafkaTemplate;
import org.springframework.stereotype.Component;

@Component
public class KafkaEventPublisher {
    private final KafkaTemplate<String, String> kafkaTemplate;
    private final boolean enabled;
    private final String topic;

    public KafkaEventPublisher(
        KafkaTemplate<String, String> kafkaTemplate,
        @Value("${visualizer.kafka-enabled:false}") boolean enabled,
        @Value("${visualizer.kafka-topic:cscedrl.training.events}") String topic
    ) {
        this.kafkaTemplate = kafkaTemplate;
        this.enabled = enabled;
        this.topic = topic;
    }

    public void publish(String runId, String json) {
        if (enabled) {
            kafkaTemplate.send(topic, runId, json);
        }
    }
}
