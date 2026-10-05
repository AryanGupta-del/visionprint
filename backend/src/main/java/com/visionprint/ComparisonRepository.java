package com.visionprint;

import org.springframework.data.jpa.repository.JpaRepository;
import java.util.List;

public interface ComparisonRepository extends JpaRepository<ComparisonRecord, Long> {
    List<ComparisonRecord> findTop50ByOrderByIdDesc();
}