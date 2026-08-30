package edu.tamu.cscedrl.visualizer;

import org.springframework.data.domain.Pageable;
import org.springframework.data.jpa.repository.JpaRepository;

import java.util.List;

public interface TrainingEventRepository extends JpaRepository<TrainingEventEntity, Long> {
    List<TrainingEventEntity> findByRunIdAndSequenceGreaterThanOrderBySequenceAsc(
        String runId,
        Long sequence,
        Pageable pageable
    );

    List<TrainingEventEntity> findByRunIdOrderBySequenceAsc(String runId);

    boolean existsByRunIdAndSequence(String runId, Long sequence);
}
