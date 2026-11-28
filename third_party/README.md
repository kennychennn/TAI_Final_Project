# Third-party source

`lasts_official/` is the upstream [LASTS repository](https://github.com/fspinna/lasts), checked out at commit `95cef75c6908f6942c7d870e5093c256eac660f6`.

The working tree has one intentional local change in `lasts/neighgen/counter_generator.py`: binary label counts are computed safely, forced-balancing sampling is capped at 30 attempts, and an explicit error is raised if both target and non-target labels cannot be generated. The change is recorded in `patches/lasts_counter_generator.patch`.

The checked-out source in this project already includes the patch. To recreate it from a clean upstream checkout at the pinned commit, apply the patch from inside this directory:

```bash
# Starting from a clean checkout at the commit above:
git -C lasts_official apply ../patches/lasts_counter_generator.patch
```

The experiment should be described as a LASTS-based adaptation. The local modification and surrogate extensions mean it is not an untouched reproduction of upstream LASTS.
