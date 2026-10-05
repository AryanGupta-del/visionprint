package com.visionprint;

import jakarta.persistence.*;
import java.time.Instant;

/** One row per comparison, stored in PostgreSQL. */
@Entity
@Table(name = "comparison_history")
public class ComparisonRecord {

    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    public Long id;

    public String image1Name;
    public String image2Name;
    public String methodRequested;   // agent / phash / orb / cnn
    public String methodsUsed;       // e.g. "phash, orb"
    public double score;
    public String verdict;           // MATCH / NO MATCH

    @Column(length = 2000)
    public String explanation;

    public Instant createdAt = Instant.now();
}