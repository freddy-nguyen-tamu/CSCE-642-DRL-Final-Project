package edu.tamu.cscedrl.visualizer;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.junit.jupiter.api.Test;
import org.mockito.ArgumentCaptor;

import java.time.Instant;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyLong;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

class TrainingEventServiceTest {
    @Test
    void ingestPersistsNewEventAndUpdatesRun() throws Exception {
        TrainingEventRepository events = mock(TrainingEventRepository.class);
        TrainingRunRepository runs = mock(TrainingRunRepository.class);
        KafkaEventPublisher kafka = mock(KafkaEventPublisher.class);
        MongoEventMirror mongo = mock(MongoEventMirror.class);
        ObjectMapper mapper = new ObjectMapper();
        TrainingEventService service = new TrainingEventService(
            events,
            runs,
            mapper,
            kafka,
            mongo
        );
        when(events.existsByRunIdAndSequence("demo", 1L)).thenReturn(false);
        when(runs.findById("demo")).thenReturn(Optional.empty());

        JsonNode event = mapper.readTree("""
            {
              "run_id":"demo",
              "sequence":1,
              "occurred_at_utc":"2026-09-03T20:00:00Z",
              "event_type":"training_step",
              "phase":"development",
              "algorithm":"ppo",
              "seed":42,
              "timestep":1000,
              "latest_reward":0.01
            }
            """);

        assertThat(service.ingest(event)).isTrue();
        ArgumentCaptor<TrainingEventEntity> eventCaptor = ArgumentCaptor.forClass(
            TrainingEventEntity.class
        );
        verify(events).save(eventCaptor.capture());
        assertThat(eventCaptor.getValue().getRunId()).isEqualTo("demo");
        assertThat(eventCaptor.getValue().getTimestep()).isEqualTo(1000L);
        ArgumentCaptor<TrainingRunEntity> runCaptor = ArgumentCaptor.forClass(
            TrainingRunEntity.class
        );
        verify(runs).save(runCaptor.capture());
        assertThat(runCaptor.getValue().getUpdatedAt()).isEqualTo(
            Instant.parse("2026-09-03T20:00:00Z")
        );
        verify(kafka).publish(anyString(), anyString());
        verify(mongo).mirror(anyString(), anyLong(), anyString());
    }

    @Test
    void duplicateSequenceIsIgnored() throws Exception {
        TrainingEventRepository events = mock(TrainingEventRepository.class);
        TrainingRunRepository runs = mock(TrainingRunRepository.class);
        KafkaEventPublisher kafka = mock(KafkaEventPublisher.class);
        MongoEventMirror mongo = mock(MongoEventMirror.class);
        ObjectMapper mapper = new ObjectMapper();
        TrainingEventService service = new TrainingEventService(
            events,
            runs,
            mapper,
            kafka,
            mongo
        );
        when(events.existsByRunIdAndSequence("demo", 1L)).thenReturn(true);
        JsonNode event = mapper.readTree("{\"run_id\":\"demo\",\"sequence\":1}");

        assertThat(service.ingest(event)).isFalse();
        verify(events, never()).save(any());
        verify(runs, never()).save(any());
    }
    @Test
    void listRunsSortsNewestFirstAndMarksAbandonedRunningHistory() {
        TrainingEventRepository events = mock(TrainingEventRepository.class);
        TrainingRunRepository runs = mock(TrainingRunRepository.class);
        KafkaEventPublisher kafka = mock(KafkaEventPublisher.class);
        MongoEventMirror mongo = mock(MongoEventMirror.class);
        TrainingEventService service = new TrainingEventService(
            events,
            runs,
            new ObjectMapper(),
            kafka,
            mongo
        );

        TrainingRunEntity oldRun = new TrainingRunEntity();
        oldRun.setRunId("old-run");
        oldRun.setStatus("running");
        oldRun.setUpdatedAt(Instant.now().minusSeconds(300));

        TrainingRunEntity currentRun = new TrainingRunEntity();
        currentRun.setRunId("current-run");
        currentRun.setStatus("running");
        currentRun.setUpdatedAt(Instant.now().minusSeconds(5));

        when(runs.findAll()).thenReturn(List.of(oldRun, currentRun));

        List<Map<String, Object>> listed = service.listRuns();

        assertThat(listed).hasSize(2);
        assertThat(listed.get(0).get("runId")).isEqualTo("current-run");
        assertThat(listed.get(0).get("stale")).isEqualTo(false);
        assertThat(listed.get(1).get("runId")).isEqualTo("old-run");
        assertThat(listed.get(1).get("stale")).isEqualTo(true);
    }

}
