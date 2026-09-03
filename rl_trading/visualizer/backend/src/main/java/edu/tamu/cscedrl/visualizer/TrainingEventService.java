package edu.tamu.cscedrl.visualizer;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.springframework.data.domain.PageRequest;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.time.Instant;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

@Service
public class TrainingEventService {
    private static final long STALE_AFTER_SECONDS = 90L;
    private final TrainingEventRepository eventRepository;
    private final TrainingRunRepository runRepository;
    private final ObjectMapper objectMapper;
    private final KafkaEventPublisher kafkaPublisher;
    private final MongoEventMirror mongoMirror;

    public TrainingEventService(
        TrainingEventRepository eventRepository,
        TrainingRunRepository runRepository,
        ObjectMapper objectMapper,
        KafkaEventPublisher kafkaPublisher,
        MongoEventMirror mongoMirror
    ) {
        this.eventRepository = eventRepository;
        this.runRepository = runRepository;
        this.objectMapper = objectMapper;
        this.kafkaPublisher = kafkaPublisher;
        this.mongoMirror = mongoMirror;
    }

    @Transactional
    public boolean ingest(JsonNode event) {
        String runId = requiredText(event, "run_id");
        long sequence = event.path("sequence").asLong(-1L);
        if (sequence < 1) {
            throw new IllegalArgumentException("Training event sequence must be positive");
        }
        if (eventRepository.existsByRunIdAndSequence(runId, sequence)) {
            return false;
        }

        String rawJson;
        try {
            rawJson = objectMapper.writeValueAsString(event);
        } catch (JsonProcessingException exc) {
            throw new IllegalArgumentException("Training event is not serializable", exc);
        }

        TrainingEventEntity entity = new TrainingEventEntity();
        entity.setRunId(runId);
        entity.setSequence(sequence);
        entity.setOccurredAt(parseInstant(event.path("occurred_at_utc").asText(null)));
        entity.setEventType(event.path("event_type").asText(null));
        entity.setPhase(event.path("phase").isNull() ? null : event.path("phase").asText(null));
        entity.setAlgorithm(event.path("algorithm").isNull() ? null : event.path("algorithm").asText(null));
        entity.setSeed(event.path("seed").isNumber() ? event.path("seed").asInt() : null);
        entity.setTimestep(event.path("timestep").isNumber() ? event.path("timestep").asLong() : null);
        entity.setRawJson(rawJson);
        eventRepository.save(entity);

        TrainingRunEntity run = runRepository.findById(runId).orElseGet(() -> {
            TrainingRunEntity created = new TrainingRunEntity();
            created.setRunId(runId);
            created.setStatus("running");
            created.setStartedAt(entity.getOccurredAt());
            return created;
        });
        run.setCurrentPhase(entity.getPhase());
        run.setCurrentAlgorithm(entity.getAlgorithm());
        run.setCurrentSeed(entity.getSeed());
        run.setCurrentTimestep(entity.getTimestep());
        run.setLastSequence(sequence);
        run.setUpdatedAt(entity.getOccurredAt());
        if ("run_complete".equals(entity.getEventType())) {
            run.setStatus("complete");
            run.setCompletedAt(entity.getOccurredAt());
        } else if ("run_failed".equals(entity.getEventType())) {
            run.setStatus("failed");
            run.setCompletedAt(entity.getOccurredAt());
        }
        JsonNode profile = event.get("profile");
        if (profile != null && profile.isTextual()) {
            run.setProfile(profile.asText());
        }
        runRepository.save(run);

        kafkaPublisher.publish(runId, rawJson);
        mongoMirror.mirror(runId, sequence, rawJson);
        return true;
    }

    @Transactional(readOnly = true)
    public List<Map<String, Object>> listEvents(
        String runId,
        long afterSequence,
        int limit
    ) {
        int safeLimit = Math.max(1, Math.min(limit, 5000));
        List<TrainingEventEntity> entities = eventRepository
            .findByRunIdAndSequenceGreaterThanOrderBySequenceAsc(
                runId,
                afterSequence,
                PageRequest.of(0, safeLimit)
            );
        List<Map<String, Object>> events = new ArrayList<>();
        for (TrainingEventEntity entity : entities) {
            events.add(parseRaw(entity.getRawJson()));
        }
        return events;
    }

    @Transactional(readOnly = true)
    public List<Map<String, Object>> replay(String runId) {
        List<Map<String, Object>> events = new ArrayList<>();
        for (TrainingEventEntity entity : eventRepository.findByRunIdOrderBySequenceAsc(runId)) {
            events.add(parseRaw(entity.getRawJson()));
        }
        return events;
    }

    @Transactional(readOnly = true)
    public List<Map<String, Object>> listRuns() {
        List<Map<String, Object>> result = new ArrayList<>();
        Instant staleBefore = Instant.now().minusSeconds(STALE_AFTER_SECONDS);
        for (TrainingRunEntity run : runRepository.findAll()) {
            Map<String, Object> row = new LinkedHashMap<>();
            row.put("runId", run.getRunId());
            row.put("status", run.getStatus());
            row.put("profile", run.getProfile());
            row.put("currentPhase", run.getCurrentPhase());
            row.put("currentAlgorithm", run.getCurrentAlgorithm());
            row.put("currentSeed", run.getCurrentSeed());
            row.put("currentTimestep", run.getCurrentTimestep());
            row.put("lastSequence", run.getLastSequence());
            row.put("startedAt", run.getStartedAt());
            row.put("completedAt", run.getCompletedAt());
            row.put("updatedAt", run.getUpdatedAt());
            row.put(
                "stale",
                "running".equals(run.getStatus())
                    && run.getCompletedAt() == null
                    && run.getUpdatedAt() != null
                    && run.getUpdatedAt().isBefore(staleBefore)
            );
            result.add(row);
        }
        result.sort((left, right) -> {
            Instant leftUpdated = (Instant) left.get("updatedAt");
            Instant rightUpdated = (Instant) right.get("updatedAt");
            if (leftUpdated == null && rightUpdated == null) {
                return String.valueOf(right.get("runId")).compareTo(String.valueOf(left.get("runId")));
            }
            if (leftUpdated == null) return 1;
            if (rightUpdated == null) return -1;
            int byUpdated = rightUpdated.compareTo(leftUpdated);
            if (byUpdated != 0) return byUpdated;
            return String.valueOf(right.get("runId")).compareTo(String.valueOf(left.get("runId")));
        });
        return result;
    }

    private Map<String, Object> parseRaw(String json) {
        try {
            @SuppressWarnings("unchecked")
            Map<String, Object> result = objectMapper.readValue(json, LinkedHashMap.class);
            return result;
        } catch (JsonProcessingException exc) {
            throw new IllegalStateException("Stored training event JSON is invalid", exc);
        }
    }

    private static String requiredText(JsonNode node, String field) {
        String value = node.path(field).asText("").trim();
        if (value.isEmpty()) {
            throw new IllegalArgumentException("Training event is missing " + field);
        }
        return value;
    }

    private static Instant parseInstant(String value) {
        if (value == null || value.isBlank()) {
            return Instant.now();
        }
        return Instant.parse(value);
    }
}
