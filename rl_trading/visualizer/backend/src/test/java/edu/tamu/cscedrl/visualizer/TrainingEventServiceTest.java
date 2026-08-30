package edu.tamu.cscedrl.visualizer;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.junit.jupiter.api.Test;
import org.mockito.ArgumentCaptor;

import java.util.List;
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
        verify(runs).save(any(TrainingRunEntity.class));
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
}
