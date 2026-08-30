package edu.tamu.cscedrl.visualizer;

import jakarta.persistence.Entity;
import jakarta.persistence.Id;
import jakarta.persistence.Table;

import java.time.Instant;

@Entity
@Table(name = "training_runs")
public class TrainingRunEntity {
    @Id
    private String runId;
    private String status;
    private String profile;
    private String currentPhase;
    private String currentAlgorithm;
    private Integer currentSeed;
    private Long currentTimestep;
    private Long lastSequence;
    private Instant startedAt;
    private Instant completedAt;
    private Instant updatedAt;

    public String getRunId() { return runId; }
    public void setRunId(String runId) { this.runId = runId; }
    public String getStatus() { return status; }
    public void setStatus(String status) { this.status = status; }
    public String getProfile() { return profile; }
    public void setProfile(String profile) { this.profile = profile; }
    public String getCurrentPhase() { return currentPhase; }
    public void setCurrentPhase(String currentPhase) { this.currentPhase = currentPhase; }
    public String getCurrentAlgorithm() { return currentAlgorithm; }
    public void setCurrentAlgorithm(String currentAlgorithm) { this.currentAlgorithm = currentAlgorithm; }
    public Integer getCurrentSeed() { return currentSeed; }
    public void setCurrentSeed(Integer currentSeed) { this.currentSeed = currentSeed; }
    public Long getCurrentTimestep() { return currentTimestep; }
    public void setCurrentTimestep(Long currentTimestep) { this.currentTimestep = currentTimestep; }
    public Long getLastSequence() { return lastSequence; }
    public void setLastSequence(Long lastSequence) { this.lastSequence = lastSequence; }
    public Instant getStartedAt() { return startedAt; }
    public void setStartedAt(Instant startedAt) { this.startedAt = startedAt; }
    public Instant getCompletedAt() { return completedAt; }
    public void setCompletedAt(Instant completedAt) { this.completedAt = completedAt; }
    public Instant getUpdatedAt() { return updatedAt; }
    public void setUpdatedAt(Instant updatedAt) { this.updatedAt = updatedAt; }
}
