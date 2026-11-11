# Q1: Is AI Agent Skill Instruction Length Associated with Reuse Across Repositories?

## Methodology

For Q1, we analyzed the GitSkills dataset to determine whether instruction length is associated with reuse across GitHub repositories. We measured instruction length using `body_chars` and counted the number of distinct repositories containing identical skill content using `file_sha`.

After excluding one record with unusable instruction-length data, we analyzed 12,999 distinct skills. We used Spearman correlation to measure the relationship between instruction length and repository reuse. We also used a Mann–Whitney U test to compare instruction lengths between skills found in one repository and skills found in multiple repositories.

## Results

Of the 12,999 skills analyzed, 10,145 (78.0%) appeared in only one repository, while 2,854 (22.0%) appeared in multiple repositories.

Skills found in one repository had a median instruction length of 4,456 characters, compared to 4,649 characters for skills found in multiple repositories. This is a difference of 193 characters.

The Spearman correlation was 0.0412 (p < 0.001), showing a statistically significant but very weak positive association between instruction length and reuse. The Mann–Whitney U test also found a statistically significant difference (U = 15,223,868, p < 0.001). However, the rank-biserial effect size was only 0.0516, indicating a very small difference between the groups.

The scatterplot showed that most skills appeared in only one repository regardless of instruction length. The boxplot also showed substantial overlap between the two groups.

## Limitations

One limitation is that we only measured exact-content reuse using `file_sha`. If a developer copied a skill and modified it, our analysis would treat it as different content rather than a reused skill.

Another limitation is that instruction length does not necessarily represent the quality or usefulness of a skill. Other factors, such as a skill's purpose or popularity, could also influence reuse.

Additionally, our analysis only examines the relationship between instruction length and reuse, so we cannot conclude that longer instructions cause skills to be reused more frequently.

## Conclusion

Our results show that instruction length has a statistically significant but very weak positive association with reuse across repositories. Although reused skills tend to have slightly longer instructions, the difference is small. Overall, instruction length alone does not appear to be a strong indicator of exact-content reuse.