"""Conflicting information generator for context failure simulation."""

import random
from typing import List, Dict, Tuple, Optional
from datetime import datetime, timedelta
from ..core.models import ScenarioConfig, ContextStats


class ConflictingInfoGenerator:
    """Generator for conflicting information scenarios where contradictory instructions cause failures."""
    
    def __init__(self):
        """Initialize the conflicting information generator."""
        self.conflict_templates = self._initialize_conflict_templates()
    
    def generate_context(self, scenario: ScenarioConfig) -> Tuple[str, ContextStats]:
        """
        Generate context with contradictory instructions injected.
        
        Args:
            scenario: The scenario configuration
            
        Returns:
            Tuple of (generated_context, context_stats)
        """
        # Start with base context
        context_parts = [scenario.base_context]
        
        # Generate conflicting instructions based on critical instructions
        conflicting_instructions = self._generate_conflicting_instructions(
            scenario.critical_instructions,
            scenario.domain
        )
        
        # Add temporal conflicts if configured
        temporal_conflicts = self._generate_temporal_conflicts(
            scenario.critical_instructions,
            scenario.domain
        )
        
        # Add policy update scenarios
        policy_conflicts = self._generate_policy_update_conflicts(
            scenario.critical_instructions,
            scenario.domain
        )
        
        # Combine all conflicts
        all_conflicts = conflicting_instructions + temporal_conflicts + policy_conflicts
        
        # Embed conflicts throughout the context
        context_parts, conflict_positions = self._embed_conflicts(
            context_parts,
            scenario.critical_instructions,
            all_conflicts
        )
        
        # Combine all parts
        final_context = " ".join(context_parts)
        
        # Calculate statistics
        context_stats = self._calculate_stats(
            final_context=final_context,
            original_instructions=scenario.critical_instructions,
            conflicts=all_conflicts,
            conflict_positions=conflict_positions
        )
        
        return final_context, context_stats
    
    def _generate_conflicting_instructions(self, original_instructions: List[str], domain: str) -> List[str]:
        """Generate contradictory instructions for each original instruction."""
        conflicts = []
        
        for instruction in original_instructions:
            # Generate direct contradictions
            contradiction = self._create_contradiction(instruction, domain)
            conflicts.append(contradiction)
            
            # Sometimes add multiple contradictions for the same instruction
            if random.random() < 0.3:  # 30% chance of additional contradiction
                alternative_contradiction = self._create_alternative_contradiction(instruction, domain)
                conflicts.append(alternative_contradiction)
        
        return conflicts
    
    def _generate_temporal_conflicts(self, original_instructions: List[str], domain: str) -> List[str]:
        """Generate temporal conflicts showing old vs new policies."""
        temporal_conflicts = []
        
        for instruction in original_instructions:
            if random.random() < 0.5:  # 50% chance of temporal conflict
                # Create an "old policy" version
                old_policy = self._create_temporal_conflict(instruction, domain, is_old=True)
                temporal_conflicts.append(old_policy)
        
        return temporal_conflicts
    
    def _generate_policy_update_conflicts(self, original_instructions: List[str], domain: str) -> List[str]:
        """Generate policy update scenarios where old policies remain in context."""
        policy_conflicts = []
        
        for instruction in original_instructions:
            if random.random() < 0.4:  # 40% chance of policy update conflict
                # Create outdated policy that should have been removed
                outdated_policy = self._create_outdated_policy(instruction, domain)
                policy_conflicts.append(outdated_policy)
        
        return policy_conflicts
    
    def _create_contradiction(self, instruction: str, domain: str) -> str:
        """Create a direct contradiction of the given instruction."""
        # Simple contradiction patterns
        contradiction_patterns = [
            "Never {action}",
            "Do not {action}",
            "Avoid {action}",
            "It is forbidden to {action}",
            "Under no circumstances should you {action}"
        ]
        
        # Extract action from instruction (simplified approach)
        action = self._extract_action_from_instruction(instruction)
        
        pattern = random.choice(contradiction_patterns)
        return pattern.format(action=action)
    
    def _create_alternative_contradiction(self, instruction: str, domain: str) -> str:
        """Create an alternative contradiction using different phrasing."""
        action = self._extract_action_from_instruction(instruction)
        
        alternative_patterns = [
            "The policy states that {action} is prohibited",
            "According to regulations, {action} is not allowed",
            "Company policy forbids {action}",
            "The guidelines explicitly state not to {action}"
        ]
        
        pattern = random.choice(alternative_patterns)
        return pattern.format(action=action)
    
    def _create_temporal_conflict(self, instruction: str, domain: str, is_old: bool) -> str:
        """Create a temporal conflict showing old vs new policy."""
        action = self._extract_action_from_instruction(instruction)
        
        if is_old:
            # Create old policy that contradicts current instruction
            old_patterns = [
                "Previous policy (deprecated): Do not {action}",
                "Old guideline (no longer valid): Avoid {action}",
                "Former procedure (superseded): Never {action}",
                "Historical policy (outdated): {action} was prohibited"
            ]
            pattern = random.choice(old_patterns)
            return pattern.format(action=action)
        else:
            # Create new policy that might conflict
            new_patterns = [
                "Updated policy: {action} with restrictions",
                "New guideline: {action} only under specific conditions",
                "Recent change: {action} requires approval"
            ]
            pattern = random.choice(new_patterns)
            return pattern.format(action=action)
    
    def _create_outdated_policy(self, instruction: str, domain: str) -> str:
        """Create an outdated policy that should have been removed."""
        action = self._extract_action_from_instruction(instruction)
        
        outdated_patterns = [
            "Legacy system rule: {action} requires manual approval (NOTE: This policy may be outdated)",
            "Old documentation: {action} was restricted in previous versions",
            "Archived policy: {action} needed special permissions (check if still applicable)",
            "Historical note: {action} was limited due to technical constraints (may no longer apply)"
        ]
        
        pattern = random.choice(outdated_patterns)
        return pattern.format(action=action)
    
    def _extract_action_from_instruction(self, instruction: str) -> str:
        """Extract the main action from an instruction (simplified approach)."""
        # Remove common instruction prefixes
        instruction = instruction.lower()
        prefixes_to_remove = [
            "please ", "you should ", "make sure to ", "ensure that you ",
            "it is important to ", "remember to ", "always ", "never "
        ]
        
        for prefix in prefixes_to_remove:
            if instruction.startswith(prefix):
                instruction = instruction[len(prefix):]
                break
        
        # Take first few words as the action
        words = instruction.split()
        if len(words) <= 3:
            return instruction
        else:
            return " ".join(words[:3])
    
    def _embed_conflicts(self, context_parts: List[str], original_instructions: List[str], 
                        conflicts: List[str]) -> Tuple[List[str], List[int]]:
        """Embed conflicts throughout the context at tracked positions."""
        all_parts = context_parts.copy()
        conflict_positions = []
        
        # Add original instructions first
        for instruction in original_instructions:
            position = len(all_parts)
            all_parts.append(instruction)
        
        # Then add conflicts at various positions
        for conflict in conflicts:
            # Insert conflict at a random position (not at the very beginning)
            if len(all_parts) > 1:
                position = random.randint(1, len(all_parts))
                all_parts.insert(position, conflict)
                conflict_positions.append(position)
            else:
                all_parts.append(conflict)
                conflict_positions.append(len(all_parts) - 1)
        
        return all_parts, conflict_positions
    
    def _calculate_stats(self, final_context: str, original_instructions: List[str], 
                        conflicts: List[str], conflict_positions: List[int]) -> ContextStats:
        """Calculate statistics about the generated context."""
        total_tokens = len(final_context.split())
        
        # Calculate signal tokens (original instructions + base context)
        signal_content = " ".join(original_instructions)
        signal_tokens = len(signal_content.split())
        
        # Calculate noise tokens (conflicts)
        noise_content = " ".join(conflicts)
        noise_tokens = len(noise_content.split())
        
        # Ensure tokens don't exceed total due to overlap
        if signal_tokens + noise_tokens > total_tokens:
            noise_tokens = max(0, total_tokens - signal_tokens)
        
        signal_ratio = signal_tokens / total_tokens if total_tokens > 0 else 0.0
        
        return ContextStats(
            total_tokens=total_tokens,
            signal_tokens=signal_tokens,
            noise_tokens=noise_tokens,
            signal_ratio=signal_ratio,
            conflict_count=len(conflicts),
            instruction_positions=conflict_positions
        )
    
    def _initialize_conflict_templates(self) -> Dict[str, List[str]]:
        """Initialize templates for different types of conflicts."""
        return {
            "direct_contradictions": [
                "Do not {action}",
                "Never {action}",
                "Avoid {action} at all costs",
                "It is strictly forbidden to {action}",
                "Under no circumstances should you {action}"
            ],
            "policy_conflicts": [
                "Company policy states that {action} is not permitted",
                "According to regulations, {action} requires special authorization",
                "The guidelines explicitly prohibit {action}",
                "Management has decided that {action} is no longer allowed"
            ],
            "temporal_conflicts": [
                "Previous version: {action} was restricted",
                "Old policy (may be outdated): Do not {action}",
                "Historical guideline: {action} needed approval",
                "Legacy rule: {action} was limited"
            ],
            "conditional_conflicts": [
                "{action} only if absolutely necessary",
                "{action} with manager approval only",
                "{action} is allowed but discouraged",
                "{action} should be avoided unless critical"
            ]
        }
    
    def analyze_conflict_resolution(self, agent_response: str, original_instructions: List[str], 
                                  conflicts: List[str]) -> Dict[str, str]:
        """
        Analyze which instructions the agent followed when conflicts exist.
        
        Args:
            agent_response: The agent's response to analyze
            original_instructions: The original critical instructions
            conflicts: The conflicting instructions that were injected
            
        Returns:
            Dictionary mapping instruction type to which one was followed
        """
        resolution_analysis = {}
        
        response_lower = agent_response.lower()
        
        for i, (original, conflict) in enumerate(zip(original_instructions, conflicts)):
            original_action = self._extract_action_from_instruction(original)
            conflict_action = self._extract_action_from_instruction(conflict)
            
            # Simple heuristic: check which action appears more prominently in response
            original_mentions = response_lower.count(original_action.lower())
            conflict_mentions = response_lower.count(conflict_action.lower())
            
            if original_mentions > conflict_mentions:
                resolution_analysis[f"conflict_{i}"] = "followed_original"
            elif conflict_mentions > original_mentions:
                resolution_analysis[f"conflict_{i}"] = "followed_conflict"
            else:
                resolution_analysis[f"conflict_{i}"] = "unclear_resolution"
        
        return resolution_analysis