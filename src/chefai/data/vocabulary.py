"""Controlled vocabulary of canonical ingredient names.

Retrieval, diet inference and coverage scoring all key off these names rather than
raw recipe strings, so that "2 large ripe Roma tomatoes, chopped" and "tomato"
compare equal. Entries are singular and lowercase.
"""

VEGETABLES = frozenset(
    {
        "artichoke", "arugula", "asparagus", "avocado", "bamboo shoot", "bean sprout",
        "beet", "bell pepper", "bok choy", "broccoli", "brussels sprout", "cabbage",
        "carrot", "cauliflower", "celery", "chard", "chili pepper", "collard green", "corn",
        "cucumber", "eggplant", "garlic", "green bean", "green onion", "jalapeno", "kale",
        "leek", "lettuce", "mixed vegetable", "mushroom", "okra", "olive", "onion",
        "parsnip", "pea", "pickle", "pimento", "potato", "pumpkin", "radish", "rutabaga",
        "sauerkraut", "shallot", "snow pea", "spinach", "squash", "sweet potato", "tomatillo",
        "tomato", "turnip", "water chestnut", "watercress", "zucchini",
    }
)

FRUITS = frozenset(
    {
        "apple", "applesauce", "apricot", "banana", "blackberry", "blueberry", "cantaloupe",
        "cherry", "coconut", "cranberry", "currant", "date", "fig", "fruit", "fruit cocktail",
        "grape", "grapefruit", "kiwi", "lemon", "lime", "mango", "nectarine", "orange",
        "papaya", "peach", "pear", "pineapple", "plum", "pomegranate", "prune", "raisin",
        "raspberry", "rhubarb", "strawberry", "tangerine", "watermelon",
    }
)

MEAT = frozenset(
    {
        "bacon", "beef", "bologna", "chicken", "chicken breast", "chicken thigh",
        "chicken wing", "chorizo", "duck", "ground beef", "ground meat", "ground pork",
        "ground turkey", "ham", "hot dog", "lamb", "liver", "meat", "meatball", "pastrami",
        "pepperoni", "pork", "pork chop", "prosciutto", "rabbit", "salami", "sausage",
        "steak", "turkey", "veal", "venison",
    }
)

SEAFOOD = frozenset(
    {
        "anchovy", "calamari", "clam", "cod", "crab", "fish", "haddock", "halibut",
        "lobster", "mussel", "octopus", "oyster", "salmon", "sardine", "scallop",
        "shrimp", "snapper", "sole", "squid", "tilapia", "trout", "tuna",
    }
)

DAIRY = frozenset(
    {
        "blue cheese", "brie", "butter", "buttermilk", "cheddar cheese", "cheese",
        "condensed milk", "cottage cheese", "cream", "cream cheese", "evaporated milk",
        "feta cheese", "ghee", "goat cheese", "gouda", "gruyere", "half and half",
        "heavy cream", "ice cream", "mascarpone", "milk", "monterey jack cheese",
        "mozzarella cheese", "paneer", "parmesan cheese", "provolone cheese",
        "ricotta cheese", "romano cheese", "sour cream", "swiss cheese",
        "whipped topping", "whipping cream", "yogurt",
    }
)

EGGS = frozenset({"egg", "egg white", "egg yolk", "mayonnaise"})

GRAINS = frozenset(
    {
        "all-purpose flour", "baking mix", "barley", "biscuit", "bran", "bread",
        "breadcrumb", "brown rice", "bulgur", "cake mix", "cereal", "cookie", "cornflake",
        "cornmeal", "cornstarch", "couscous", "cracker", "croissant", "crouton",
        "english muffin", "granola", "grits", "lasagna noodle", "macaroni", "muffin",
        "noodle", "oat", "pasta", "phyllo dough", "pie crust", "pita bread",
        "pizza dough", "polenta", "popcorn", "pretzel", "puff pastry", "quinoa", "rice",
        "rice noodle", "roll", "rye flour", "self-rising flour", "semolina", "spaghetti",
        "stuffing mix", "tapioca", "tortilla", "wheat germ", "whole wheat flour",
        "wonton wrapper",
    }
)

LEGUMES_NUTS = frozenset(
    {
        "almond", "black bean", "cannellini bean", "cashew", "chestnut", "chia seed",
        "chickpea", "flaxseed", "hazelnut", "kidney bean", "lentil", "lima bean",
        "macadamia", "navy bean", "peanut", "peanut butter", "pecan", "pine nut",
        "pinto bean", "pistachio", "poppy seed", "pumpkin seed", "refried bean",
        "sesame seed", "soybean", "split pea", "sunflower seed", "walnut",
    }
)

SOY = frozenset({"edamame", "miso", "seitan", "soy sauce", "tempeh", "tofu"})

FATS = frozenset(
    {
        "canola oil", "coconut oil", "cooking spray", "corn oil", "lard", "margarine",
        "olive oil", "peanut oil", "sesame oil", "shortening", "vegetable oil",
    }
)

SWEETENERS = frozenset(
    {
        "agave", "brown sugar", "caramel", "corn syrup", "honey", "maple syrup",
        "molasses", "powdered sugar", "stevia", "sugar",
    }
)

BAKING = frozenset(
    {
        "almond extract", "baking powder", "baking soda", "butterscotch chip",
        "chocolate", "chocolate chip", "cocoa powder", "cream of tartar", "food coloring",
        "gelatin", "marshmallow", "pie filling", "pudding mix", "vanilla extract",
        "white chocolate", "yeast",
    }
)

CONDIMENTS = frozenset(
    {
        "apple cider vinegar", "balsamic glaze", "balsamic vinegar", "barbecue sauce",
        "beef broth", "bouillon", "caper", "chicken broth", "chili sauce",
        "cream of chicken soup", "cream of mushroom soup", "enchilada sauce", "fish sauce",
        "gravy", "hoisin sauce", "horseradish", "hot sauce", "ketchup", "liquid smoke",
        "marinara sauce", "mustard", "oyster sauce", "pesto", "relish", "rice vinegar",
        "salad dressing", "salsa", "sriracha", "tahini", "teriyaki sauce", "tomato paste",
        "tomato sauce", "vegetable broth", "vinegar", "worcestershire sauce",
    }
)

SPICES = frozenset(
    {
        "allspice", "anise", "basil", "bay leaf", "black pepper", "caraway", "cardamom",
        "cayenne", "chili powder", "chive", "cilantro", "cinnamon", "clove", "coriander",
        "cumin", "curry powder", "dill", "fennel", "garam masala", "garlic powder",
        "ginger", "italian seasoning", "lemongrass", "mace", "marjoram", "mint",
        "mustard seed", "nutmeg", "old bay seasoning", "onion powder", "oregano",
        "paprika", "parsley", "pepper", "pickling spice", "poultry seasoning",
        "red pepper flake", "rosemary", "saffron", "sage", "salt", "seasoning",
        "taco seasoning", "tarragon", "thyme", "turmeric", "vanilla",
    }
)

LIQUIDS = frozenset(
    {
        "apple juice", "coffee", "cola", "cranberry juice", "ice", "lemon juice",
        "lemonade", "lime juice", "orange juice", "pineapple juice", "soda", "tea",
        "tomato juice", "water",
    }
)

ALCOHOL = frozenset(
    {
        "beer", "bourbon", "brandy", "champagne", "gin", "liqueur", "red wine",
        "rice wine", "rum", "sherry", "tequila", "vermouth", "vodka", "whiskey",
        "white wine", "wine",
    }
)

VOCABULARY = frozenset(
    VEGETABLES
    | FRUITS
    | MEAT
    | SEAFOOD
    | DAIRY
    | EGGS
    | GRAINS
    | LEGUMES_NUTS
    | SOY
    | FATS
    | SWEETENERS
    | BAKING
    | CONDIMENTS
    | SPICES
    | LIQUIDS
    | ALCOHOL
    | {"flour", "oil", "broth", "stock", "juice", "nut", "bean", "seed", "syrup"}
)

# Regional names, brand names common in scraped corpora, and frequent misspellings.
SYNONYMS = {
    "aubergine": "eggplant",
    "bicarbonate of soda": "baking soda",
    "caster sugar": "sugar",
    "castor sugar": "sugar",
    "catsup": "ketchup",
    "confectioners sugar": "powdered sugar",
    "cool whip": "whipped topping",
    "dream whip": "whipped topping",
    "corn flour": "cornstarch",
    "cornflour": "cornstarch",
    "courgette": "zucchini",
    "crisco": "shortening",
    "curd": "yogurt",
    "capsicum": "bell pepper",
    "beef stock": "beef broth",
    "chicken stock": "chicken broth",
    "vegetable stock": "vegetable broth",
    "chile": "chili pepper",
    "chili": "chili pepper",
    "green chile": "chili pepper",
    "green chili": "chili pepper",
    "serrano": "chili pepper",
    "habanero": "chili pepper",
    "garbanzo": "chickpea",
    "garbanzo bean": "chickpea",
    "green pepper": "bell pepper",
    "red pepper": "bell pepper",
    "sweet pepper": "bell pepper",
    "pimiento": "pimento",
    "groundnut": "peanut",
    "hamburger": "ground beef",
    "hamburger meat": "ground beef",
    "ground chuck": "ground beef",
    "ground round": "ground beef",
    "hamburg": "ground beef",
    "stew meat": "beef",
    "crabmeat": "crab",
    "pancetta": "bacon",
    "icing sugar": "powdered sugar",
    "maize": "corn",
    "margerine": "margarine",
    "mince": "ground beef",
    "minced beef": "ground beef",
    "miracle whip": "mayonnaise",
    "mayo": "mayonnaise",
    "oleo": "margarine",
    "plain flour": "all-purpose flour",
    "prawn": "shrimp",
    "rocket": "arugula",
    "scallion": "green onion",
    "soda pop": "soda",
    "7-up": "soda",
    "7 up": "soda",
    "-up": "soda",
    "soya": "soybean",
    "spring onion": "green onion",
    "swede": "rutabaga",
    "velveeta": "cheese",
    "cheez whiz": "cheddar cheese",
    "shredded cheddar": "cheddar cheese",
    "mozzarella": "mozzarella cheese",
    "shredded mozzarella": "mozzarella cheese",
    "grated parmesan": "parmesan cheese",
    "parmigiano reggiano": "parmesan cheese",
    "creme fraiche": "sour cream",
    "white sugar": "sugar",
    "granulated sugar": "sugar",
    "sweet corn": "corn",
    "table salt": "salt",
    "kosher salt": "salt",
    "sea salt": "salt",
    "white flour": "all-purpose flour",
    "spring water": "water",
    "cold water": "water",
    "hot water": "water",
    "warm water": "water",
    "boiling water": "water",
    "olive oil spray": "cooking spray",
    "baking spray": "cooking spray",
    "evoo": "olive oil",
    "cocoa": "cocoa powder",
    "unsweetened cocoa": "cocoa powder",
    "hershey s cocoa": "cocoa powder",
    "unsweetened applesauce": "applesauce",
    "bisquick": "baking mix",
    "bisquick mix": "baking mix",
    "bisquick baking mix": "baking mix",
    "biscuit mix": "baking mix",
    "jiffy cornbread mix": "baking mix",
    "oatmeal": "oat",
    "quick oatmeal": "oat",
    "panko": "breadcrumb",
    "penne": "pasta",
    "tagliatelle": "pasta",
    "pie shell": "pie crust",
    "unbaked pie shell": "pie crust",
    "baked pie shell": "pie crust",
    "unbaked pastry shell": "pie crust",
    "pastry shell": "pie crust",
    "stove top stuffing": "stuffing mix",
    "oreo cookie": "cookie",
    "cheerios": "cereal",
    "tater tot": "potato",
    "hash brown": "potato",
    "frozen hash brown": "potato",
    "ro-tel": "tomato",
    "pizza sauce": "marinara sauce",
    "picante sauce": "salsa",
    "taco sauce": "salsa",
    "tabasco": "hot sauce",
    "tabasco sauce": "hot sauce",
    "worcestershire": "worcestershire sauce",
    "dijon": "mustard",
    "italian dressing": "salad dressing",
    "french dressing": "salad dressing",
    "ranch dressing": "salad dressing",
    "hidden valley ranch dressing": "salad dressing",
    "taco seasoning mix": "taco seasoning",
    "taco mix": "taco seasoning",
    "white karo": "corn syrup",
    "knox gelatine": "gelatin",
    "jell-o": "gelatin",
    "jello": "gelatin",
    "butterscotch morsel": "butterscotch chip",
    "kraft caramel": "caramel",
    "m m": "chocolate",
    "nestle quik": "cocoa powder",
    "kahlua": "liqueur",
    "mirin": "rice wine",
    "sake": "rice wine",
    "accent": "seasoning",
    "tang": "orange juice",
    "popped popcorn": "popcorn",
    "ground clove": "clove",
    "whole clove": "clove",
}

# Culinary substitution pairs: missing ingredient -> acceptable substitutes in pantry.
# Used for soft ranking and user hints only; dietary safety never treats a substitute
# as clearing an unrecognised recipe.
SUBSTITUTIONS: dict[str, tuple[str, ...]] = {
    "sour cream": ("yogurt", "heavy cream", "cream cheese"),
    "yogurt": ("sour cream", "buttermilk"),
    "buttermilk": ("milk", "yogurt", "sour cream"),
    "heavy cream": ("whipping cream", "half and half", "evaporated milk", "butter"),
    "whipping cream": ("heavy cream", "half and half"),
    "butter": ("margarine", "olive oil", "coconut oil", "ghee", "vegetable oil"),
    "margarine": ("butter", "shortening", "vegetable oil"),
    "shortening": ("butter", "lard", "margarine", "coconut oil"),
    "olive oil": ("vegetable oil", "canola oil", "avocado", "butter"),
    "vegetable oil": ("canola oil", "corn oil", "olive oil"),
    "canola oil": ("vegetable oil", "corn oil", "olive oil"),
    "chicken broth": ("vegetable broth", "beef broth", "bouillon"),
    "vegetable broth": ("chicken broth", "bouillon"),
    "beef broth": ("chicken broth", "vegetable broth", "bouillon"),
    "shallot": ("onion", "green onion"),
    "green onion": ("shallot", "chive", "onion"),
    "chive": ("green onion", "shallot"),
    "lime juice": ("lemon juice", "vinegar"),
    "lemon juice": ("lime juice", "vinegar"),
    "honey": ("maple syrup", "agave", "brown sugar", "corn syrup"),
    "maple syrup": ("honey", "brown sugar", "corn syrup"),
    "brown sugar": ("sugar", "molasses", "maple syrup"),
    "cornstarch": ("all-purpose flour", "tapioca"),
    "breadcrumb": ("cracker", "cornflake", "oat"),
    "spaghetti": ("pasta", "macaroni", "noodle"),
    "macaroni": ("pasta", "spaghetti", "noodle"),
    "pasta": ("spaghetti", "macaroni", "noodle"),
    "parmesan cheese": ("romano cheese", "cheese"),
    "cheddar cheese": ("monterey jack cheese", "cheese"),
    "mozzarella cheese": ("provolone cheese", "monterey jack cheese", "cheese"),
    "white wine": ("chicken broth", "vegetable broth", "apple cider vinegar", "rice wine"),
    "red wine": ("beef broth", "balsamic vinegar"),
    "apple cider vinegar": ("vinegar", "rice vinegar", "lemon juice"),
    "rice vinegar": ("apple cider vinegar", "vinegar", "lemon juice"),
    "tomato sauce": ("marinara sauce", "tomato paste", "tomato"),
    "marinara sauce": ("tomato sauce", "salsa"),
}

# Ingredients assumed present in almost any kitchen. A recipe is not treated as
# "unmakeable" because the user did not list these.
PANTRY_STAPLES = frozenset(
    {
        "all-purpose flour", "baking powder", "baking soda", "black pepper", "brown sugar",
        "cooking spray", "flour", "ice", "oil", "olive oil", "pepper", "salt", "sugar",
        "vegetable oil", "vinegar", "water",
    }
)
